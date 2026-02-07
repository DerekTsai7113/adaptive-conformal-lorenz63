
import numpy as np
import pandas as pd
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import seaborn as sns

from config import ExperimentConfig, set_random_seeds
from lorenz63 import generate_lorenz63_dataset, Lorenz63Params
from dataset import make_supervised_dataset, StandardScaler
from model import LSTMForecaster
from train import train_lstm_model
from evaluate import run_rollout_conformal_experiment, rollout_closed_loop
from adaptive_conformal import run_adaptive_conformal_experiment
from metrics import (
    compute_comprehensive_metrics, 
    SpatialGrid, 
    compute_regional_coverage,
    compare_methods
)

import torch


def setup_experiment_logger(log_dir: Path, experiment_name: str) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"{experiment_name}.log"
    
    logger = logging.getLogger('master_experiment')
    logger.setLevel(logging.INFO)
    logger.handlers = []
    
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def load_or_generate_data(
    config: ExperimentConfig,
    sigma_noise: float,
    logger: logging.Logger
) -> Dict:
    data_dir = Path(config.data_dir)
    data_file = data_dir / f"lorenz63_noise_{sigma_noise:.1f}.npz"
    
    if data_file.exists():
        logger.info(f"Loading data from {data_file}")
        data = np.load(data_file)
        
        clean = data['clean_states'][0]
        noisy = data['noisy_states'][0]
        
        logger.info(f"Loaded single trajectory: {clean.shape}")
    else:
        logger.info(f"Generating new data with σ_noise={sigma_noise}")
        
        params = Lorenz63Params(
            sigma=config.lorenz63.sigma,
            rho=config.lorenz63.rho,
            beta=config.lorenz63.beta
        )
        

        clean, noisy, _ = generate_lorenz63_dataset(
            Ninit=1,
            T=config.integration.T,
            dt=config.integration.dt,
            sigma_noise=sigma_noise,
            burn_in=config.integration.burn_in,
            params=params,
            seed=config.random_seed
        )
        
        clean = clean[0]
        noisy = noisy[0]
        

        data_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            data_file,
            clean_states=np.array([clean]),
            noisy_states=np.array([noisy])
        )
        logger.info(f"Data saved to {data_file}")
    

    train_series = noisy[config.data_split.train_start:config.data_split.train_end]
    cal_series = noisy[config.data_split.cal_start:config.data_split.cal_end]
    test_series = noisy[config.data_split.test_start:config.data_split.test_end]
    
    logger.info(f"Data split - Train: {len(train_series)}, "
                f"Cal: {len(cal_series)}, Test: {len(test_series)}")
    
    return {
        'clean': clean,
        'noisy': noisy,
        'train_series': train_series,
        'cal_series': cal_series,
        'test_series': test_series
    }


def load_or_train_model(
    config: ExperimentConfig,
    noisy_trajectory: np.ndarray,
    sigma_noise: float,
    logger: logging.Logger,
    force_retrain: bool = False
) -> tuple:

    model_dir = Path(config.model_dir)
    model_file = model_dir / f"lstm_noise_{sigma_noise:.1f}.pt"
    dataset_file = model_dir / f"dataset_noise_{sigma_noise:.1f}.npz"
    scaler_file = model_dir / f"dataset_noise_{sigma_noise:.1f}_scaler.pkl"
    
    if model_file.exists() and dataset_file.exists() and scaler_file.exists() and not force_retrain:
        logger.info(f"Loading pre-trained model from {model_file}")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = LSTMForecaster(
            input_dim=config.lstm.input_dim,
            hidden_size=config.lstm.hidden_size,
            num_layers=config.lstm.num_layers,
            output_dim=config.lstm.output_dim
        ).to(device)
        
        model.load_state_dict(torch.load(model_file, map_location=device))
        model.eval()
        
        from dataset import load_dataset
        dataset_dict = load_dataset(str(dataset_file))
        scaler = dataset_dict['scaler']
        
        logger.info("Model and dataset loaded successfully")
        history = None
        
    else:
        logger.info(f"Training new model for σ_noise={sigma_noise}")
        
        from dataset import prepare_lstm_dataset, save_dataset
        
        dataset_dict = prepare_lstm_dataset(
            trajectories=noisy_trajectory.reshape(1, -1, 3),  # Add batch dimension
            train_start=config.data_split.train_start,
            train_end=config.data_split.train_end,
            cal_start=config.data_split.cal_start,
            cal_end=config.data_split.cal_end,
            test_start=config.data_split.test_start,
            test_end=config.data_split.test_end,
            window_size=config.lstm.window_size,
            normalize=True,
            val_split=config.lstm.val_split
        )
        
        scaler = dataset_dict['scaler']
        
        # Train model using the project's API
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model, history = train_lstm_model(
            dataset_dict=dataset_dict,
            config=config,
            device=device
        )
        
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_file)
        save_dataset(dataset_dict, str(dataset_file))
        
        logger.info(f"Model saved to {model_file}")
        logger.info(f"Dataset saved to {dataset_file}")
    
    return model, scaler, history


def evaluate_single_config(
    model,
    scaler,
    cal_series: np.ndarray,
    test_series: np.ndarray,
    config: ExperimentConfig,
    sigma_noise: float,
    logger: logging.Logger
) -> Dict:
    logger.info(f"\n{'='*80}")
    logger.info(f"EVALUATING: σ_noise={sigma_noise}")
    logger.info(f"{'='*80}\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    window_size = config.lstm.window_size
    
    # Step 1: Split Conformal (Baseline) - FIXED function name
    logger.info("Step 1: Running split conformal experiment...")
    split_results = run_rollout_conformal_experiment(
        model=model,
        cal_series=cal_series,
        test_series=test_series,
        window_size=window_size,
        horizons=config.forecast.horizons,
        alpha=config.conformal.alpha,
        scaler=scaler,
        device=device,
        logger=logger
    )
    
    # Step 2: Adaptive Conformal
    logger.info("\nStep 2: Running adaptive conformal experiment...")
    
    max_h = max(config.forecast.horizons)
    test_starts = np.arange(window_size, len(test_series) - max_h, 10)
    
    logger.info(f"Generating closed-loop rollouts (h={max_h}, n_starts={len(test_starts)})...")
    test_predictions_closed = []
    test_targets_closed = []
    
    for start_t in test_starts:
        pred = rollout_closed_loop(
            model=model,
            true_series=test_series,
            start_t=start_t,
            horizon=max_h,
            window_size=window_size,
            scaler=scaler,
            device=device
        )
        target = test_series[start_t + 1:start_t + 1 + max_h]
        
        test_predictions_closed.append(pred)
        test_targets_closed.append(target)
    
    test_predictions_closed = np.array(test_predictions_closed)
    test_targets_closed = np.array(test_targets_closed)
    
    logger.info(f"Closed-loop predictions shape: {test_predictions_closed.shape}")
    
    # Get calibration residuals
    from evaluate import rollout_open_loop, compute_residuals, compute_conformal_quantile
    
    cal_starts = np.arange(window_size, len(cal_series) - 1, 10)
    cal_preds = []
    cal_targets = []
    
    for start_t in cal_starts:
        pred = rollout_open_loop(
            model=model,
            true_series=cal_series,
            start_t=start_t,
            horizon=1,
            window_size=window_size,
            scaler=scaler,
            device=device
        )
        target = cal_series[start_t + 1:start_t + 2]
        cal_preds.append(pred[0])
        cal_targets.append(target[0])
    
    cal_preds = np.array(cal_preds)
    cal_targets = np.array(cal_targets)
    cal_residuals = compute_residuals(cal_preds, cal_targets, mode='euclidean')
    
    logger.info(f"Calibration: n={len(cal_residuals)}, "
                f"mean={np.mean(cal_residuals):.4f}, "
                f"median={np.median(cal_residuals):.4f}")
    
    split_quantile = compute_conformal_quantile(cal_residuals, config.conformal.alpha)
    
    # Run adaptive methods
    adaptive_results = run_adaptive_conformal_experiment(
        test_predictions_closed=test_predictions_closed,
        test_targets_closed=test_targets_closed,
        cal_residuals=cal_residuals,
        horizons=config.forecast.horizons,
        rolling_window_sizes=config.conformal.rolling_window_sizes,
        ewma_lambdas=config.conformal.ewma_lambdas,
        alpha=config.conformal.alpha,
        update_frequency=config.conformal.update_frequency,
        split_quantile=split_quantile
    )
    
    # Step 3: Regional Analysis
    logger.info("\nStep 3: Computing regional analysis...")
    
    grid = SpatialGrid(
        x_range=config.region.x_range,
        y_range=config.region.y_range,
        grid_size=config.region.grid_size
    )
    
    regional_results = {}
    
    h = max(config.forecast.horizons)
    logger.info(f"Regional analysis for h={h}...")
    
    split_preds = test_predictions_closed[:, :h, :]
    split_targets = test_targets_closed[:, :h, :]
    split_lower = split_preds - split_quantile
    split_upper = split_preds + split_quantile
    
    regional_stats_split, coverage_map_split, count_map_split = compute_regional_coverage(
        targets=split_targets,
        lower_bounds=split_lower,
        upper_bounds=split_upper,
        grid=grid,
        mode='joint'
    )
    
    regional_results[h] = {
        'split': {
            'coverage_map': coverage_map_split.tolist(),
            'count_map': count_map_split.tolist(),
            'n_active_regions': len(regional_stats_split)
        }
    }
    
    if 0.95 in config.conformal.ewma_lambdas:
        ewma_data = adaptive_results[h]['ewma'][0.95]
        ewma_quantiles = ewma_data['quantiles_used']
        
        ewma_lower = split_preds - ewma_quantiles[:, :h, np.newaxis]
        ewma_upper = split_preds + ewma_quantiles[:, :h, np.newaxis]
        
        regional_stats_ewma, coverage_map_ewma, count_map_ewma = compute_regional_coverage(
            targets=split_targets,
            lower_bounds=ewma_lower,
            upper_bounds=ewma_upper,
            grid=grid,
            mode='joint'
        )
        
        regional_results[h]['ewma_0.95'] = {
            'coverage_map': coverage_map_ewma.tolist(),
            'count_map': count_map_ewma.tolist(),
            'n_active_regions': len(regional_stats_ewma)
        }
    
    results = {
        'sigma_noise': sigma_noise,
        'split_conformal': split_results,
        'adaptive_conformal': adaptive_results,
        'regional_analysis': regional_results,
        'calibration': {
            'n_samples': len(cal_residuals),
            'residual_mean': float(np.mean(cal_residuals)),
            'residual_std': float(np.std(cal_residuals)),
            'quantile': float(split_quantile)
        }
    }
    
    return results


def aggregate_results_to_dataframe(all_results: Dict) -> pd.DataFrame:
    rows = []
    
    for sigma_noise, results in all_results.items():
        split_res = results['split_conformal']
        adaptive_res = results['adaptive_conformal']
        
        for h in split_res.keys():
            open_data = split_res[h]['open']
            rows.append({
                'sigma_noise': sigma_noise,
                'horizon': h,
                'method': 'split',
                'mode': 'open',
                'param': None,
                'coverage': open_data['conformal']['coverage'],
                'width': open_data['conformal']['width'],
                'rmse': open_data['rollout']['rmse_overall'],
                'quantile': open_data['conformal']['quantile']
            })
            
            closed_data = split_res[h]['closed']
            rows.append({
                'sigma_noise': sigma_noise,
                'horizon': h,
                'method': 'split',
                'mode': 'closed',
                'param': None,
                'coverage': closed_data['conformal']['coverage'],
                'width': closed_data['conformal']['width'],
                'rmse': closed_data['rollout']['rmse_overall'],
                'quantile': closed_data['conformal']['quantile']
            })
            
            for W, roll_data in adaptive_res[h]['rolling'].items():
                rows.append({
                    'sigma_noise': sigma_noise,
                    'horizon': h,
                    'method': 'rolling',
                    'mode': 'closed',
                    'param': W,
                    'coverage': roll_data['coverage_overall'],
                    'width': roll_data['avg_width'],
                    'rmse': closed_data['rollout']['rmse_overall'],
                    'quantile': np.mean(roll_data['quantiles_used'])
                })
            
            for lam, ewma_data in adaptive_res[h]['ewma'].items():
                rows.append({
                    'sigma_noise': sigma_noise,
                    'horizon': h,
                    'method': 'ewma',
                    'mode': 'closed',
                    'param': lam,
                    'coverage': ewma_data['coverage_overall'],
                    'width': ewma_data['avg_width'],
                    'rmse': closed_data['rollout']['rmse_overall'],
                    'quantile': np.mean(ewma_data['quantiles_used'])
                })
    
    return pd.DataFrame(rows)


def plot_coverage_vs_horizon(df: pd.DataFrame, save_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, sigma in enumerate(sorted(df['sigma_noise'].unique())):
        ax = axes[idx]
        df_noise = df[df['sigma_noise'] == sigma]
        
        split_open = df_noise[(df_noise['method'] == 'split') & (df_noise['mode'] == 'open')]
        split_closed = df_noise[(df_noise['method'] == 'split') & (df_noise['mode'] == 'closed')]
        
        ax.plot(split_open['horizon'], split_open['coverage'], 
                'o-', label='Split (open)', linewidth=2, markersize=8)
        ax.plot(split_closed['horizon'], split_closed['coverage'], 
                's-', label='Split (closed)', linewidth=2, markersize=8)
        
        ewma_best = df_noise[df_noise['method'] == 'ewma'].groupby('horizon')['coverage'].max()
        rolling_best = df_noise[df_noise['method'] == 'rolling'].groupby('horizon')['coverage'].max()
        
        ax.plot(ewma_best.index, ewma_best.values, 
                '^-', label='EWMA (best)', linewidth=2, markersize=8)
        ax.plot(rolling_best.index, rolling_best.values, 
                'v-', label='Rolling (best)', linewidth=2, markersize=8)
        
        ax.axhline(0.9, color='k', linestyle='--', alpha=0.5, label='Target (0.9)')
        ax.set_xlabel('Horizon', fontsize=12)
        ax.set_ylabel('Coverage', fontsize=12)
        ax.set_title(f'σ_noise = {sigma}', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.6, 1.0)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'coverage_vs_horizon.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_coverage_width_tradeoff(df: pd.DataFrame, save_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, h in enumerate(sorted(df['horizon'].unique())):
        ax = axes[idx]
        df_h = df[df['horizon'] == h]
        
        for method in ['split', 'rolling', 'ewma']:
            df_method = df_h[df_h['method'] == method]
            if method == 'split':
                df_method = df_method[df_method['mode'] == 'closed']
            
            ax.scatter(df_method['width'], df_method['coverage'],
                      label=method, alpha=0.7, s=100)
        
        ax.axhline(0.9, color='k', linestyle='--', alpha=0.5)
        ax.set_xlabel('Width', fontsize=12)
        ax.set_ylabel('Coverage', fontsize=12)
        ax.set_title(f'Horizon = {h}', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'coverage_width_tradeoff.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_regional_coverage_heatmap(regional_results: Dict, save_dir: Path, grid: SpatialGrid):
    for h, methods in regional_results.items():
        n_methods = len(methods)
        fig, axes = plt.subplots(1, n_methods, figsize=(6*n_methods, 5))
        
        if n_methods == 1:
            axes = [axes]
        
        for idx, (method_name, data) in enumerate(methods.items()):
            ax = axes[idx]
            coverage_map = np.array(data['coverage_map'])
            
            im = ax.imshow(coverage_map.T, origin='lower', cmap='RdYlGn', 
                          vmin=0.5, vmax=1.0, aspect='auto',
                          extent=[grid.x_range[0], grid.x_range[1],
                                 grid.y_range[0], grid.y_range[1]])
            
            ax.set_xlabel('x', fontsize=12)
            ax.set_ylabel('y', fontsize=12)
            ax.set_title(f'{method_name} (h={h})', fontsize=14)
            
            plt.colorbar(im, ax=ax, label='Coverage')
        
        plt.tight_layout()
        plt.savefig(save_dir / f'regional_coverage_h{h}.png', dpi=300, bbox_inches='tight')
        plt.close()


def run_master_experiment(
    config: Optional[ExperimentConfig] = None,
    force_retrain: bool = False,
    experiment_name: Optional[str] = None
) -> Dict:
    if config is None:
        config = ExperimentConfig()
    
    if experiment_name is None:
        experiment_name = f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    set_random_seeds(config.random_seed)
    
    results_dir = Path(config.results_dir) / experiment_name
    figures_dir = Path(config.figures_dir) / experiment_name
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    logger = setup_experiment_logger(Path(config.logs_dir), experiment_name)
    
    logger.info("="*80)
    logger.info("MASTER EXPERIMENT STARTING")
    logger.info("="*80)
    logger.info(f"Experiment name: {experiment_name}")
    logger.info(f"Random seed: {config.random_seed}")
    logger.info(f"Noise levels: {config.noise.sigma_noise_levels}")
    logger.info(f"Horizons: {config.forecast.horizons}")
    logger.info(f"Rolling windows: {config.conformal.rolling_window_sizes}")
    logger.info(f"EWMA lambdas: {config.conformal.ewma_lambdas}")
    logger.info("")
    
    config.save(str(results_dir / 'config.json'))
    
    all_results = {}
    
    for sigma_noise in config.noise.sigma_noise_levels:
        logger.info(f"\n{'#'*80}")
        logger.info(f"# NOISE LEVEL: σ = {sigma_noise}")
        logger.info(f"{'#'*80}\n")
        
        data = load_or_generate_data(config, sigma_noise, logger)
        
        model, scaler, history = load_or_train_model(
            config, data['noisy'], sigma_noise, logger, force_retrain
        )
        
        results = evaluate_single_config(
            model=model,
            scaler=scaler,
            cal_series=data['cal_series'],
            test_series=data['test_series'],
            config=config,
            sigma_noise=sigma_noise,
            logger=logger
        )
        
        all_results[sigma_noise] = results
        
        def serialize_results(obj):
            """Convert numpy types and handle non-serializable objects"""
            if isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: serialize_results(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [serialize_results(item) for item in obj]
            else:
                
                try:
                    json.dumps(obj)
                    return obj
                except (TypeError, ValueError):
                    return str(type(obj))
        
        serialized_results = serialize_results(results)
        
        with open(results_dir / f'results_noise_{sigma_noise:.1f}.json', 'w') as f:
            json.dump(serialized_results, f, indent=2)
        
        logger.info(f"\nResults for σ={sigma_noise} saved.")
    
    logger.info("\n" + "="*80)
    logger.info("AGGREGATING RESULTS")
    logger.info("="*80 + "\n")
    
    df_results = aggregate_results_to_dataframe(all_results)
    
    df_results.to_csv(results_dir / 'master_results.csv', index=False)
    logger.info(f"Master results table saved: {results_dir / 'master_results.csv'}")
    
    logger.info("\n" + "="*80)
    logger.info("RESULTS SUMMARY")
    logger.info("="*80 + "\n")
    
    summary = df_results.groupby(['method', 'horizon']).agg({
        'coverage': ['mean', 'std'],
        'width': ['mean', 'std']
    }).round(4)
    
    logger.info("\nAverage coverage and width by method:")
    logger.info(str(summary))
    
    logger.info("\n" + "="*80)
    logger.info("GENERATING FIGURES")
    logger.info("="*80 + "\n")
    
    plot_coverage_vs_horizon(df_results, figures_dir)
    logger.info(f"Coverage vs horizon plot saved")
    
    plot_coverage_width_tradeoff(df_results, figures_dir)
    logger.info(f"Coverage-width tradeoff plot saved")
    
    grid = SpatialGrid(
        x_range=config.region.x_range,
        y_range=config.region.y_range,
        grid_size=config.region.grid_size
    )
    
    for sigma_noise in config.noise.sigma_noise_levels:
        regional_data = all_results[sigma_noise]['regional_analysis']
        plot_regional_coverage_heatmap(regional_data, figures_dir, grid)
    
    logger.info(f"Regional heatmaps saved")
    
    logger.info("\n" + "="*80)
    logger.info("EXPERIMENT COMPLETED SUCCESSFULLY")
    logger.info("="*80)
    logger.info(f"\nResults directory: {results_dir}")
    logger.info(f"Figures directory: {figures_dir}")
    logger.info(f"Master table: {results_dir / 'master_results.csv'}")
    
    return {
        'all_results': all_results,
        'dataframe': df_results,
        'experiment_name': experiment_name,
        'results_dir': str(results_dir),
        'figures_dir': str(figures_dir)
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run master experiment')
    parser.add_argument('--force-retrain', action='store_true',
                       help='Force model retraining even if saved models exist')
    parser.add_argument('--experiment-name', type=str, default=None,
                       help='Name for this experiment run')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to config JSON file')
    
    args = parser.parse_args()
    
    if args.config:
        config = ExperimentConfig.load(args.config)
    else:
        config = ExperimentConfig()
    
    results = run_master_experiment(
        config=config,
        force_retrain=args.force_retrain,
        experiment_name=args.experiment_name
    )
    
    print("\n" + "="*80)
    print("EXPERIMENT COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {results['results_dir']}")
    print(f"Figures saved to: {results['figures_dir']}")
    print(f"\nMaster results table: {results['results_dir']}/master_results.csv")