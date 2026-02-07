
import os
import sys
import numpy as np
import torch
import pickle
from pathlib import Path
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import ExperimentConfig
from model import LSTMForecaster
from dataset import TimeSeriesScaler
from evaluate import (
    evaluate_rollout,
    split_conformal_prediction,
    run_rollout_conformal_experiment,
    rollout_open_loop,
    rollout_closed_loop
)
from utils import (
    setup_logger,
    save_metrics,
    plot_forecast_comparison
)


def load_trained_model(model_path: str, config: ExperimentConfig, device):
    model = LSTMForecaster(
        input_dim=config.lstm.input_dim,
        hidden_size=config.lstm.hidden_size,
        num_layers=config.lstm.num_layers,
        output_dim=config.lstm.output_dim,
        dropout=config.lstm.dropout
    ).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, checkpoint


def load_data_and_scaler(data_dir: str, config: ExperimentConfig):
    """
    Each trajectory is T=10000 steps and the config split
    [0,6000] / [6001,8000] / [8001,10000]
    """
    sigma_noise = config.noise.sigma_noise_levels[0]
    data_file = os.path.join(data_dir, f'raw_trajectories_noise{sigma_noise}.npz')

    if not os.path.exists(data_file):
        raise FileNotFoundError(
            f"Data file not found: {data_file}\n"
            f"Please run 'python main.py' first to generate the data."
        )

    data = np.load(data_file)
    noisy_trajectories = data['noisy_trajectories'] 

    single_traj = noisy_trajectories[0]  # (T, d)

    print(f"Loaded data from {data_file}")
    print(f"  Full shape: {noisy_trajectories.shape}")
    print(f"  Using trajectory 0: {single_traj.shape}")

    train_series = single_traj[config.data_split.train_start:config.data_split.train_end]
    cal_series   = single_traj[config.data_split.cal_start  :config.data_split.cal_end]
    test_series  = single_traj[config.data_split.test_start :config.data_split.test_end]

    scaler = TimeSeriesScaler()
    scaler.fit(train_series)

    print(f"Data split (single trajectory, no splicing):")
    print(f"  Train: {train_series.shape}  [{config.data_split.train_start}, {config.data_split.train_end})")
    print(f"  Cal:   {cal_series.shape}  [{config.data_split.cal_start}, {config.data_split.cal_end})")
    print(f"  Test:  {test_series.shape}  [{config.data_split.test_start}, {config.data_split.test_end})")

    return train_series, cal_series, test_series, scaler


def plot_coverage_vs_horizon(results: dict, horizons: list, save_path: str):

    fig, axes = plt.subplots(1, len(horizons) + 1, figsize=(5 * (len(horizons) + 1), 5))

    for idx, h in enumerate(horizons):
        ax = axes[idx]
        steps = np.arange(1, h + 1)

        open_cov   = results[h]['open']['conformal']['coverage_per_step']
        closed_cov = results[h]['closed']['conformal']['coverage_per_step']

        ax.plot(steps, open_cov,   'g-', label='Open-loop',  linewidth=2)
        ax.plot(steps, closed_cov, 'r-', label='Closed-loop', linewidth=2)
        ax.axhline(y=0.9, color='k', linestyle='--', label='Target 90%', alpha=0.5)

        ax.set_xlabel('Forecast Step', fontsize=11)
        ax.set_ylabel('Coverage' if idx == 0 else '', fontsize=11)
        ax.set_title(f'h = {h}', fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.05])

    ax = axes[-1]
    x_pos = np.arange(len(horizons))
    bar_w = 0.35

    open_covs   = [results[h]['open']['conformal']['coverage']   for h in horizons]
    closed_covs = [results[h]['closed']['conformal']['coverage'] for h in horizons]

    ax.bar(x_pos - bar_w/2, open_covs,   bar_w, color='green',  alpha=0.7, label='Open-loop')
    ax.bar(x_pos + bar_w/2, closed_covs, bar_w, color='red',    alpha=0.7, label='Closed-loop')
    ax.axhline(y=0.9, color='k', linestyle='--', alpha=0.5, label='Target 90%')

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'h={h}' for h in horizons], fontsize=11)
    ax.set_ylabel('Overall Coverage', fontsize=11)
    ax.set_title('Summary', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.05])

    fig.suptitle('Coverage: Open-loop vs Closed-loop (split conformal, same quantile)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Coverage plot saved to {save_path}")
    plt.close()


def plot_rmse_vs_horizon(results: dict, horizons: list, save_path: str):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for h in horizons:
        open_rmse = results[h]['open']['rollout']['rmse_per_step']
        closed_rmse = results[h]['closed']['rollout']['rmse_per_step']
        
        steps = np.arange(1, len(open_rmse) + 1)
        ax.plot(steps, open_rmse, 'g-', label=f'Open-loop (h={h})', linewidth=2, alpha=0.7)
        ax.plot(steps, closed_rmse, 'r--', label=f'Closed-loop (h={h})', linewidth=2, alpha=0.7)
    
    ax.set_xlabel('Forecast Step', fontsize=12)
    ax.set_ylabel('RMSE', fontsize=12)
    ax.set_title('RMSE vs Forecast Step', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"RMSE plot saved to {save_path}")
    plt.close()


def plot_example_forecast(model, test_series, window_size, horizon, scaler, device, save_path):

    start_t = np.random.randint(window_size, len(test_series) - horizon)
    
    history = test_series[start_t - window_size:start_t]
    
    truth = test_series[start_t + 1:start_t + 1 + horizon]
    
    # Open-loop
    open_preds = rollout_open_loop(
        model=model,
        true_series=test_series,
        start_t=start_t,
        horizon=horizon,
        window_size=window_size,
        scaler=scaler,
        device=device
    )
    
    # Closed-loop
    closed_preds = rollout_closed_loop(
        model=model,
        true_series=test_series,
        start_t=start_t,
        horizon=horizon,
        window_size=window_size,
        scaler=scaler,
        device=device
    )
    
    plot_forecast_comparison(
        history=history,
        truth=truth,
        open_loop_preds=open_preds,
        closed_loop_preds=closed_preds,
        title=f"Forecast Comparison (h={horizon})",
        save_path=save_path,
        show=False
    )


def main():

    config = ExperimentConfig()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    results_dir = Path("./results")
    figures_dir = Path("./figures")
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)
    
    logger = setup_logger("./logs", "evaluation")
    logger.info("Starting rollout and conformal prediction evaluation")
    
    logger.info("\n" + "-"*60)
    logger.info("Loading trained model...")
    logger.info("-"*60)
    model_path = "./models/best_model.pth"
    
    if not os.path.exists(model_path):
        logger.error(f"Model not found at {model_path}")
        logger.error("Please train the model first using: python main.py")
        return
    
    model, checkpoint = load_trained_model(model_path, config, device)
    logger.info(f"Model loaded from {model_path}")
    logger.info(f"  Best validation loss: {checkpoint.get('val_loss', 'N/A')}")
    logger.info(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    

    logger.info("\n" + "-"*60)
    logger.info("Loading data...")
    logger.info("-"*60)
    train_series, cal_series, test_series, scaler = load_data_and_scaler("./data", config)
    
    horizons = config.forecast.horizons
    logger.info(f"\nEvaluating horizons: {horizons}")
    logger.info(f"Window size: {config.lstm.window_size}")
    logger.info(f"Alpha (miscoverage): {config.conformal.alpha}")
    

    logger.info("\n" + "="*60)
    logger.info("STEP 4: ROLLOUT EVALUATION")
    logger.info("="*60)
    
    results = run_rollout_conformal_experiment(
        model=model,
        cal_series=cal_series,
        test_series=test_series,
        window_size=config.lstm.window_size,
        horizons=horizons,
        alpha=config.conformal.alpha,
        scaler=scaler,
        device=device,
        logger=logger
    )
    
    results_file = results_dir / "rollout_conformal_results.pkl"
    with open(results_file, 'wb') as f:
        pickle.dump(results, f)
    logger.info(f"\nResults saved to {results_file}")

    logger.info("\n" + "="*60)
    logger.info("SUMMARY TABLE")
    logger.info("="*60)
    
    summary = []
    for h in horizons:
        for mode in ['open', 'closed']:
            row = {
                'horizon':          h,
                'mode':             mode,
                'rmse':             results[h][mode]['rollout']['rmse_overall'],
                'coverage_joint':   results[h][mode]['conformal']['coverage'],         
                'coverage_perdim':  results[h][mode]['conformal']['coverage_perdim'],    
                'width':            results[h][mode]['conformal']['width'],
                'quantile':         results[h][mode]['conformal']['quantile']
            }
            summary.append(row)

            logger.info(f"h={h:3d} | {mode:6s} | "
                       f"RMSE={row['rmse']:.4f} | "
                       f"Cov(joint)={row['coverage_joint']:.4f} | "
                       f"Cov(perdim)={row['coverage_perdim']:.4f} | "
                       f"Width={row['width']:.4f}")

    import pandas as pd
    df = pd.DataFrame(summary)
    csv_file = results_dir / "summary_table.csv"
    df.to_csv(csv_file, index=False)
    logger.info(f"\nSummary table saved to {csv_file}")
    

    logger.info("\n" + "="*60)
    logger.info("GENERATING PLOTS")
    logger.info("="*60)
    

    plot_coverage_vs_horizon(
        results=results,
        horizons=horizons,
        save_path=figures_dir / "coverage_vs_horizon.png"
    )
    

    plot_rmse_vs_horizon(
        results=results,
        horizons=horizons,
        save_path=figures_dir / "rmse_vs_horizon.png"
    )
    
    for h in horizons:
        plot_example_forecast(
            model=model,
            test_series=test_series,
            window_size=config.lstm.window_size,
            horizon=h,
            scaler=scaler,
            device=device,
            save_path=figures_dir / f"example_forecast_h{h}.png"
        )
    
    logger.info("\nAll plots saved to ./figures/")
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("="*80)
    print("\nKey Findings (coverage = joint):")
    print("-" * 50)
    print(f"  {'h':>4} | {'Mode':<8} | {'RMSE':>7} | {'Cov(joint)':>10} | {'Cov(perdim)':>11}")
    print(f"  {'-'*4}-+-{'-'*8}-+-{'-'*7}-+-{'-'*10}-+-{'-'*11}")

    for h in horizons:
        for mode in ['open', 'closed']:
            rmse   = results[h][mode]['rollout']['rmse_overall']
            cov_j  = results[h][mode]['conformal']['coverage']
            cov_pd = results[h][mode]['conformal']['coverage_perdim']
            print(f"  {h:>4} | {mode:<8} | {rmse:>7.4f} | {cov_j:>10.4f} | {cov_pd:>11.4f}")

    print(f"\n  Coverage degradation (joint, open - closed):")
    for h in horizons:
        deg = (results[h]['open']['conformal']['coverage']
             - results[h]['closed']['conformal']['coverage'])
        print(f"    h={h:>3}: {deg:+.4f}")
    
    print("\n" + "="*80)
    print("Results saved to:")
    print(f"  - {results_file}")
    print(f"  - {csv_file}")
    print(f"  - ./figures/*.png")
    print("="*80 + "\n")
    
    logger.info("Evaluation pipeline completed successfully!")


if __name__ == "__main__":
    main()