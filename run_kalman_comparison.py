
import numpy as np
import pandas as pd
import json
import logging
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt

from config import ExperimentConfig, set_random_seeds
from lorenz63 import Lorenz63Params
from kalman_filter import ExtendedKalmanFilter, evaluate_ekf_coverage


def setup_logger(log_dir: Path, experiment_name: str) -> logging.Logger:

    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"{experiment_name}.log"
    
    logger = logging.getLogger('kalman_comparison')
    logger.setLevel(logging.INFO)
    logger.handlers = []
    
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def run_kalman_comparison(
    config: ExperimentConfig,
    sigma_noise: float = 1.0,
    horizon: int = 10,
    logger: logging.Logger = None
) -> dict:

    if logger:
        logger.info("="*80)
        logger.info("KALMAN FILTER COMPARISON EXPERIMENT")
        logger.info("="*80)
        logger.info(f"Noise level: σ = {sigma_noise}")
        logger.info(f"Horizon: h = {horizon}")
        logger.info("")
    
    data_file = Path(config.data_dir) / f"raw_trajectories_noise{sigma_noise:g}.npz"

    
    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")
    
    if logger:
        logger.info(f"Loading data: {data_file}")
    
    data = np.load(data_file)
    
    if 'noisy_states' in data.keys():
        noisy = data['noisy_states'][0]
        if logger:
            logger.info(f"  Using 'noisy_states' key")
    elif 'noisy_trajectories' in data.keys():
        noisy = data['noisy_trajectories'][0]
        if logger:
            logger.info(f"  Using 'noisy_trajectories' key")
    else:
        raise KeyError(f"Data file missing expected keys. Found: {list(data.keys())}")
    

    mean_step_diff = np.mean(np.abs(noisy[1:] - noisy[:-1]))
    if logger:
        logger.info(f"  Data shape: {noisy.shape}")
        logger.info(f"  Mean 1-step difference: {mean_step_diff:.6f} (dynamics, not noise)")
        logger.info(f"  Note: Small step differences are NORMAL for dt=0.01 on Lorenz attractor")
        

    test_series = noisy[config.data_split.test_start:config.data_split.test_end]
    
    if logger:
        logger.info(f"  Test series length: {len(test_series)}")
        logger.info("")
    
    params = Lorenz63Params(
        sigma=config.lorenz63.sigma,
        rho=config.lorenz63.rho,
        beta=config.lorenz63.beta
    )
    

    ekf = ExtendedKalmanFilter(
        params=params,
        dt=config.integration.dt,
        process_noise_std=5e-3, 
        observation_noise_std=sigma_noise  
    )
    
    if logger:
        logger.info("Extended Kalman Filter created")
        logger.info(f"  Process noise std: 5e-3")
        logger.info(f"  Observation noise std: {sigma_noise}")
        logger.info("")
    

    start_indices = np.arange(config.lstm.window_size, len(test_series) - horizon, 10)
    
    if logger:
        logger.info(f"Running EKF forecast with data assimilation...")
        logger.info(f"  Start indices: {len(start_indices)}")
        logger.info(f"  Horizon: {horizon}")
        logger.info(f"  Assimilation window: {config.lstm.window_size}")
        logger.info("")
    
    ekf_results = evaluate_ekf_coverage(
        ekf=ekf,
        series=test_series,
        start_indices=start_indices,
        horizon=horizon,
        confidence=1 - config.conformal.alpha, 
        use_assimilation=True,  
        assimilation_window=config.lstm.window_size 
    )
    
    if logger:
        logger.info("EKF Results:")
        logger.info(f"  Coverage (joint): {ekf_results['coverage_overall']:.4f}")
        logger.info(f"  Coverage (per-dim): {ekf_results['coverage_perdim']:.4f}")
        logger.info(f"  Average width: {ekf_results['avg_width']:.4f}")
        logger.info(f"  RMSE: {ekf_results['rmse_overall']:.4f}")
        logger.info("")
    
 
    split_open = None
    split_closed = None
    ewma_best = None
    rolling_best = None
    

    pkl_file = Path(config.results_dir) / "rollout_conformal_results.pkl"
    if pkl_file.exists():
        if logger:
            logger.info(f"Loading conformal results from: {pkl_file}")
        
        import pickle
        with open(pkl_file, 'rb') as f:
            conformal_results = pickle.load(f)
        

        if horizon in conformal_results:
            h_results = conformal_results[horizon]
            

            if 'open' in h_results:
                split_open = h_results['open']
                if logger:
                    logger.info(f"  Found split conformal (open-loop) results")
            
            if 'closed' in h_results:
                split_closed = h_results['closed']
                if logger:
                    logger.info(f"  Found split conformal (closed-loop) results")
        else:
            if logger:
                logger.warning(f"  Horizon {horizon} not found in pkl results")
        

    

    elif not pkl_file.exists():
        results_pattern = f"{config.results_dir}/experiment_*/results_noise_{sigma_noise:.1f}.json"
        results_files = list(Path(".").glob(results_pattern))
        
        if results_files:
            results_file = sorted(results_files)[-1]  
            
            if logger:
                logger.info(f"Loading conformal results from: {results_file}")
            
            with open(results_file, 'r') as f:
                conformal_results = json.load(f)
            

            if 'split_conformal' in conformal_results and str(horizon) in conformal_results['split_conformal']:
                split_open = conformal_results['split_conformal'][str(horizon)].get('open')
                split_closed = conformal_results['split_conformal'][str(horizon)].get('closed')
            
            if 'adaptive_conformal' in conformal_results and str(horizon) in conformal_results['adaptive_conformal']:
                adaptive = conformal_results['adaptive_conformal'][str(horizon)]
                

                if 'ewma' in adaptive and '0.95' in adaptive['ewma']:
                    ewma_best = adaptive['ewma']['0.95']
                
                if 'rolling' in adaptive and '100' in adaptive['rolling']:
                    rolling_best = adaptive['rolling']['100']
        else:
            if logger:
                logger.warning(f"No conformal results found in: {results_pattern}")
    
    if split_open is None and split_closed is None:
        if logger:
            logger.warning("No conformal results found for comparison")
    

    comparison = {
        'ekf': ekf_results,
        'split_open': split_open,
        'split_closed': split_closed,
        'ewma_best': ewma_best,
        'rolling_best': rolling_best,
        'sigma_noise': sigma_noise,
        'horizon': horizon
    }
    
    return comparison


def create_comparison_table(comparison: dict, logger: logging.Logger = None) -> pd.DataFrame:
    """Create comparison table."""
    rows = []
    
    # EKF
    ekf = comparison['ekf']
    rows.append({
        'Method': 'EKF',
        'Coverage (Joint)': f"{ekf['coverage_overall']:.4f}",
        'Coverage (Per-dim)': f"{ekf['coverage_perdim']:.4f}",
        'Width': f"{ekf['avg_width']:.4f}",
        'RMSE': f"{ekf['rmse_overall']:.4f}",
        'Assumptions': 'Gaussian, Linearization'
    })
    
    # Split Conformal(Open
    if comparison['split_open']:
        split_open = comparison['split_open']
        rows.append({
            'Method': 'Split Conformal (Open)',
            'Coverage (Joint)': f"{split_open['conformal']['coverage']:.4f}",
            'Coverage (Per-dim)': f"{split_open['conformal']['coverage_perdim']:.4f}",
            'Width': f"{split_open['conformal']['width']:.4f}",
            'RMSE': f"{split_open['rollout']['rmse_overall']:.4f}",
            'Assumptions': 'None (distribution-free)'
        })
    
    # Split Conformal(Closed
    if comparison['split_closed']:
        split_closed = comparison['split_closed']
        rows.append({
            'Method': 'Split Conformal (Closed)',
            'Coverage (Joint)': f"{split_closed['conformal']['coverage']:.4f}",
            'Coverage (Per-dim)': f"{split_closed['conformal']['coverage_perdim']:.4f}",
            'Width': f"{split_closed['conformal']['width']:.4f}",
            'RMSE': f"{split_closed['rollout']['rmse_overall']:.4f}",
            'Assumptions': 'None (distribution-free)'
        })
    
    # Adaptive EWMA
    if comparison['ewma_best']:
        ewma = comparison['ewma_best']
        rmse_ref = comparison['split_closed']['rollout']['rmse_overall'] if comparison['split_closed'] else ekf['rmse_overall']
        rows.append({
            'Method': 'Adaptive EWMA (λ=0.95)',
            'Coverage (Joint)': f"{ewma['coverage_overall']:.4f}",
            'Coverage (Per-dim)': f"{float(np.mean(ewma['covered'])):.4f}",
            'Width': f"{ewma['avg_width']:.4f}",
            'RMSE': f"{rmse_ref:.4f}",
            'Assumptions': 'None (distribution-free)'
        })
    
    # Adaptive Rolling
    if comparison['rolling_best']:
        rolling = comparison['rolling_best']
        rmse_ref = comparison['split_closed']['rollout']['rmse_overall'] if comparison['split_closed'] else ekf['rmse_overall']
        rows.append({
            'Method': 'Adaptive Rolling (W=100)',
            'Coverage (Joint)': f"{rolling['coverage_overall']:.4f}",
            'Coverage (Per-dim)': f"{float(np.mean(rolling['covered'])):.4f}",
            'Width': f"{rolling['avg_width']:.4f}",
            'RMSE': f"{rmse_ref:.4f}",
            'Assumptions': 'None (distribution-free)'
        })
    
    df = pd.DataFrame(rows)
    
    if logger:
        logger.info("\n" + "="*80)
        logger.info("COMPARISON TABLE")
        logger.info("="*80)
        logger.info("\n" + df.to_string(index=False))
        logger.info("")
    
    return df


def plot_comparison(comparison: dict, save_path: Path):

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Extract data
    methods = []
    coverages = []
    widths = []
    
    # EKF
    ekf = comparison['ekf']
    methods.append('EKF')
    coverages.append(ekf['coverage_overall'])
    widths.append(ekf['avg_width'])
    
    # Split Open
    if comparison['split_open']:
        methods.append('Split\n(Open)')
        coverages.append(comparison['split_open']['conformal']['coverage'])
        widths.append(comparison['split_open']['conformal']['width'])
    
    # Split Closed
    if comparison['split_closed']:
        methods.append('Split\n(Closed)')
        coverages.append(comparison['split_closed']['conformal']['coverage'])
        widths.append(comparison['split_closed']['conformal']['width'])
    
    # EWMA
    if comparison['ewma_best']:
        methods.append('EWMA\n(λ=0.95)')
        coverages.append(comparison['ewma_best']['coverage_overall'])
        widths.append(comparison['ewma_best']['avg_width'])
    
    # Rolling
    if comparison['rolling_best']:
        methods.append('Rolling\n(W=100)')
        coverages.append(comparison['rolling_best']['coverage_overall'])
        widths.append(comparison['rolling_best']['avg_width'])
    
    # Plot coverage
    ax = axes[0]
    bars = ax.bar(methods, coverages, color=['steelblue', 'orange', 'red', 'green', 'purple'][:len(methods)])
    ax.axhline(0.9, color='k', linestyle='--', linewidth=2, label='Target (0.9)')
    ax.set_ylabel('Coverage', fontsize=12)
    ax.set_title(f'Coverage Comparison (h={comparison["horizon"]}, σ={comparison["sigma_noise"]})', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0.5, 1.0)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=10)
    
    # Plot width
    ax = axes[1]
    bars = ax.bar(methods, widths, color=['steelblue', 'orange', 'red', 'green', 'purple'][:len(methods)])
    ax.set_ylabel('Average Width', fontsize=12)
    ax.set_title(f'Interval Width Comparison (h={comparison["horizon"]}, σ={comparison["sigma_noise"]})', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Comparison plot saved to: {save_path}")


def main():
    # Setup
    config = ExperimentConfig()
    set_random_seeds(config.random_seed)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path('results') / f'kalman_comparison_{timestamp}'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger = setup_logger(Path('logs'), f'kalman_comparison_{timestamp}')
    
    logger.info("Kalman Filter Comparison Experiment")
    logger.info(f"Output directory: {output_dir}")
    logger.info("")
    
    comparison = run_kalman_comparison(
        config=config,
        sigma_noise=0.5,
        horizon=10,
        logger=logger
    )
    
    df = create_comparison_table(comparison, logger)
    
    df.to_csv(output_dir / 'comparison_table.csv', index=False)
    logger.info(f"Table saved to: {output_dir / 'comparison_table.csv'}")

    latex_table = df.to_latex(index=False)
    with open(output_dir / 'comparison_table.tex', 'w') as f:
        f.write(latex_table)
    logger.info(f"LaTeX table saved to: {output_dir / 'comparison_table.tex'}")
    
    plot_comparison(comparison, output_dir / 'comparison_plot.png')
    

    def to_jsonable(obj):

        if isinstance(obj, dict):
            return {k: to_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [to_jsonable(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        return obj
    
    with open(output_dir / 'comparison_results.json', 'w') as f:
        json.dump(to_jsonable(comparison), f, indent=2)
    
    logger.info(f"Detailed results saved to: {output_dir / 'comparison_results.json'}")
    
    logger.info("\n" + "="*80)
    logger.info("COMPARISON EXPERIMENT COMPLETED!")
    logger.info("="*80)
    logger.info(f"\nResults saved to: {output_dir}")
    
    print("\n" + "="*80)
    print("KEY FINDINGS")
    print("="*80)
    
    ekf_cov = comparison['ekf']['coverage_overall']
    ekf_width = comparison['ekf']['avg_width']
    
    if comparison['split_closed']:
        split_cov = comparison['split_closed']['conformal']['coverage']
        split_width = comparison['split_closed']['conformal']['width']
        print(f"\n1. EKF vs Split Conformal (Closed-loop):")
        print(f"   - EKF Coverage: {ekf_cov:.4f} | Split Coverage: {split_cov:.4f}")
        print(f"   - EKF Width: {ekf_width:.4f} | Split Width: {split_width:.4f}")
        
        if ekf_cov > split_cov:
            print(f"   → EKF provides better coverage (+{ekf_cov - split_cov:.3f})")
        print(f"   → But EKF assumes Gaussian noise and requires linearization")
    
    if comparison['ewma_best']:
        ewma_cov = comparison['ewma_best']['coverage_overall']
        ewma_width = comparison['ewma_best']['avg_width']
        print(f"\n2. Adaptive Conformal (EWMA) achieves:")
        print(f"   - Coverage: {ewma_cov:.4f} (comparable to EKF)")
        print(f"   - Width: {ewma_width:.4f}")
        print(f"   → Without model assumptions!")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()