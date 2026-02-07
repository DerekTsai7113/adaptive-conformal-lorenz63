
import os
import sys
import numpy as np
import torch
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg') 

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import ExperimentConfig
from model  import LSTMForecaster
from dataset import TimeSeriesScaler
from evaluate import (
    evaluate_rollout,
    compute_residuals,
    compute_conformal_quantile,
    apply_conformal_interval,
    compute_coverage
)
from adaptive_conformal import run_adaptive_conformal_experiment



def load_trained_model(model_path: str, config: ExperimentConfig, device):
    """Load trained LSTM model from checkpoint."""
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

    sigma_noise = config.noise.sigma_noise_levels[0]
    data_file   = os.path.join(data_dir, f'raw_trajectories_noise{sigma_noise}.npz')

    if not os.path.exists(data_file):
        raise FileNotFoundError(
            f"Data file not found: {data_file}\n"
            f"Run 'python main.py' first."
        )

    data  = np.load(data_file)
    traj  = data['noisy_trajectories'][0]   # (T, d) – trajectory 0 only

    train = traj[config.data_split.train_start : config.data_split.train_end]
    cal   = traj[config.data_split.cal_start   : config.data_split.cal_end]
    test  = traj[config.data_split.test_start  : config.data_split.test_end]

    scaler = TimeSeriesScaler()
    scaler.fit(train)

    print(f"Loaded trajectory 0 from {data_file}")
    print(f"  train {train.shape}  cal {cal.shape}  test {test.shape}")
    return train, cal, test, scaler




def collect_rollout_data(model, cal_series, test_series, config, scaler, device):
    max_h      = max(config.forecast.horizons)
    window_size = config.lstm.window_size
    alpha      = config.conformal.alpha

    # starting indices
    cal_starts  = np.arange(window_size, len(cal_series)  - max_h, 10)
    test_starts = np.arange(window_size, len(test_series) - max_h, 10)

    print(f"\nRunning rollouts  (max_h={max_h}, "
          f"cal_starts={len(cal_starts)}, test_starts={len(test_starts)}) …")

    print("  [Cal]  open-loop …", end=" ", flush=True)
    cal_open = evaluate_rollout(
        model=model, series=cal_series, start_indices=cal_starts,
        horizon=max_h, window_size=window_size, rollout_mode='open',
        scaler=scaler, device=device
    )
    print("done")

    print("  [Test] open-loop …", end=" ", flush=True)
    test_open = evaluate_rollout(
        model=model, series=test_series, start_indices=test_starts,
        horizon=max_h, window_size=window_size, rollout_mode='open',
        scaler=scaler, device=device
    )
    print("done")

    print("  [Test] closed-loop …", end=" ", flush=True)
    test_closed = evaluate_rollout(
        model=model, series=test_series, start_indices=test_starts,
        horizon=max_h, window_size=window_size, rollout_mode='closed',
        scaler=scaler, device=device
    )
    print("done")

    cal_residuals  = compute_residuals(
        cal_open['predictions'][:, 0, :],
        cal_open['targets'][:, 0, :],
        mode='euclidean'
    )
    split_quantile = compute_conformal_quantile(cal_residuals, alpha)

    print(f"\n  Calibration: n={len(cal_residuals)}  "
          f"residual_mean={np.mean(cal_residuals):.4f}  "
          f"split_quantile={split_quantile:.4f}")

    return {
        'cal_residuals':           cal_residuals,
        'split_quantile':          split_quantile,
        'test_open_predictions':   test_open['predictions'],
        'test_open_targets':       test_open['targets'],
        'test_closed_predictions': test_closed['predictions'],
        'test_closed_targets':     test_closed['targets'],
    }



def compute_split_per_step(raw, horizons, alpha):
    q = raw['split_quantile']
    split_open_cov   = {}
    split_closed_cov = {}

    for h in horizons:
        # open
        op = raw['test_open_predictions'][:, :h, :]
        ot = raw['test_open_targets'][:, :h, :]
        lo, hi = apply_conformal_interval(op, q)
        split_open_cov[h] = np.array([
            compute_coverage(ot[:, s, :], lo[:, s, :], hi[:, s, :], mode='joint')
            for s in range(h)
        ])

        # closed
        cp = raw['test_closed_predictions'][:, :h, :]
        ct = raw['test_closed_targets'][:, :h, :]
        lo, hi = apply_conformal_interval(cp, q)
        split_closed_cov[h] = np.array([
            compute_coverage(ct[:, s, :], lo[:, s, :], hi[:, s, :], mode='joint')
            for s in range(h)
        ])

    return split_open_cov, split_closed_cov



C_OPEN     = '#2ca02c'   # green
C_CLOSED   = '#d62728'   # red
C_SPLIT    = '#1f77b4'   # blue
C_ROLLING  = ['#ff7f0e', '#9467bd', '#8c564b', '#e377c2']   # 4 W values
C_EWMA     = ['#17becf', '#bcbd22', '#7f7f7f']               # 3 λ values


def plot_fig6_1(split_open_cov, split_closed_cov, horizons, save_path):

    fig, axes = plt.subplots(1, len(horizons), figsize=(5.5 * len(horizons), 4.5),
                             sharey=True)
    if len(horizons) == 1:
        axes = [axes]

    for ax, h in zip(axes, horizons):
        steps = np.arange(1, h + 1)
        ax.plot(steps, split_open_cov[h],   color=C_OPEN,   linewidth=2, label='Open-loop')
        ax.plot(steps, split_closed_cov[h], color=C_CLOSED, linewidth=2, label='Closed-loop')
        ax.axhline(0.9, color='k', linestyle='--', alpha=0.5, label='Target 90 %')
        ax.set_title(f'h = {h}', fontsize=13, fontweight='bold')
        ax.set_xlabel('Forecast step')
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9)

    axes[0].set_ylabel('Joint coverage')
    fig.suptitle('Fig 6.1  –  Coverage degradation (split conformal)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved {save_path}")
    plt.close()


def plot_fig6_2(adaptive_results, split_closed_cov, horizons, config, save_path):

    Ws   = config.conformal.rolling_window_sizes
    lams = config.conformal.ewma_lambdas

    fig, axes = plt.subplots(1, len(horizons), figsize=(5.5 * len(horizons), 4.5),
                             sharey=True)
    if len(horizons) == 1:
        axes = [axes]

    for ax, h in zip(axes, horizons):
        steps = np.arange(1, h + 1)

        ax.plot(steps, split_closed_cov[h], color=C_SPLIT,
                linewidth=2.5, linestyle='--', label='Split (closed)')

        # rolling window curves
        for i, W in enumerate(Ws):
            cov = adaptive_results[h]['rolling'][W]['coverage_per_step']
            ax.plot(steps, cov, color=C_ROLLING[i % len(C_ROLLING)],
                    linewidth=1.5, label=f'Rolling W={W}')

        # EWMA curves
        for i, lam in enumerate(lams):
            cov = adaptive_results[h]['ewma'][lam]['coverage_per_step']
            ax.plot(steps, cov, color=C_EWMA[i % len(C_EWMA)],
                    linewidth=1.5, linestyle=':', label=f'EWMA λ={lam}')

        ax.axhline(0.9, color='k', linestyle='--', alpha=0.4)
        ax.set_title(f'h = {h}', fontsize=13, fontweight='bold')
        ax.set_xlabel('Forecast step')
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5, ncol=2, loc='lower left')

    axes[0].set_ylabel('Joint coverage')
    fig.suptitle('Fig 6.2  –  Adaptive vs split conformal',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved {save_path}")
    plt.close()


def plot_fig6_3(adaptive_results, split_closed_cov, horizons, config, save_path):

    Ws   = config.conformal.rolling_window_sizes
    lams = config.conformal.ewma_lambdas
    alpha = config.conformal.alpha
    q_split = None  

    fig, ax = plt.subplots(figsize=(8, 5.5))

    for h in horizons:
        sq = adaptive_results[h]['split_quantile']
        if sq is not None:
            cov = float(np.mean(split_closed_cov[h]))
            width = 2.0 * sq
            ax.scatter(width, cov, s=120, c=C_SPLIT, edgecolors='k',
                       zorder=5, marker='D')
            ax.annotate(f'Split h={h}', (width, cov),
                        textcoords="offset points", xytext=(8, 4), fontsize=8)

    for i, W in enumerate(Ws):
        widths = []
        covs   = []
        for h in horizons:
            r = adaptive_results[h]['rolling'][W]
            widths.append(r['avg_width'])
            covs.append(r['coverage_overall'])
        ax.scatter(widths, covs, s=70, c=C_ROLLING[i % len(C_ROLLING)],
                   edgecolors='k', linewidths=0.7, label=f'Rolling W={W}')


    for i, lam in enumerate(lams):
        widths = []
        covs   = []
        for h in horizons:
            r = adaptive_results[h]['ewma'][lam]
            widths.append(r['avg_width'])
            covs.append(r['coverage_overall'])
        ax.scatter(widths, covs, s=70, c=C_EWMA[i % len(C_EWMA)],
                   edgecolors='k', linewidths=0.7, marker='^',
                   label=f'EWMA λ={lam}')

    ax.axhline(0.9, color='k', linestyle='--', alpha=0.4, label='Target 90 %')
    ax.set_xlabel('Average interval width', fontsize=12)
    ax.set_ylabel('Overall joint coverage', fontsize=12)
    ax.set_title('Fig 6.3  –  Coverage–width trade-off', fontsize=14, fontweight='bold')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.25)
    ax.set_ylim(0.5, 1.05)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved {save_path}")
    plt.close()


def plot_fig6_4(adaptive_results, horizons, config, save_path):

    Ws   = config.conformal.rolling_window_sizes
    lams = config.conformal.ewma_lambdas

    fig, axes = plt.subplots(1, len(horizons), figsize=(5.5 * len(horizons), 4.5),
                             sharey=True)
    if len(horizons) == 1:
        axes = [axes]

    for ax, h in zip(axes, horizons):
        steps = np.arange(1, h + 1)

        # split baseline
        sq = adaptive_results[h]['split_quantile']
        if sq is not None:
            ax.axhline(sq, color=C_SPLIT, linestyle='--', linewidth=2,
                       label=f'Split q={sq:.2f}')

        # rolling
        for i, W in enumerate(Ws):
            q_steps = adaptive_results[h]['rolling'][W]['quantile_per_step']
            ax.plot(steps, q_steps, color=C_ROLLING[i % len(C_ROLLING)],
                    linewidth=1.5, label=f'Rolling W={W}')

        # EWMA
        for i, lam in enumerate(lams):
            q_steps = adaptive_results[h]['ewma'][lam]['quantile_per_step']
            ax.plot(steps, q_steps, color=C_EWMA[i % len(C_EWMA)],
                    linewidth=1.5, linestyle=':', label=f'EWMA λ={lam}')

        ax.set_title(f'h = {h}', fontsize=13, fontweight='bold')
        ax.set_xlabel('Forecast step')
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5, ncol=2, loc='upper left')

    axes[0].set_ylabel('Quantile  q_t')
    fig.suptitle('Fig 6.4  –  Quantile evolution  (adaptive calibration)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved {save_path}")
    plt.close()




def build_summary_table(adaptive_results, split_open_cov, split_closed_cov,
                        horizons, config):
 
    rows = []
    Ws   = config.conformal.rolling_window_sizes
    lams = config.conformal.ewma_lambdas
    sq   = None  

    for h in horizons:
        sq = adaptive_results[h]['split_quantile']

        rows.append({
            'horizon': h,
            'method':  'split',
            'mode':    'open',
            'param':   'q={:.3f}'.format(sq) if sq else 'N/A',
            'coverage': float(np.mean(split_open_cov[h])),
            'width':   2.0 * sq if sq else None
        })

        rows.append({
            'horizon': h,
            'method':  'split',
            'mode':    'closed',
            'param':   'q={:.3f}'.format(sq) if sq else 'N/A',
            'coverage': float(np.mean(split_closed_cov[h])),
            'width':   2.0 * sq if sq else None
        })

        for W in Ws:
            r = adaptive_results[h]['rolling'][W]
            rows.append({
                'horizon': h,
                'method':  'rolling',
                'mode':    'closed',
                'param':   f'W={W}',
                'coverage': r['coverage_overall'],
                'width':   r['avg_width']
            })

        for lam in lams:
            r = adaptive_results[h]['ewma'][lam]
            rows.append({
                'horizon': h,
                'method':  'ewma',
                'mode':    'closed',
                'param':   f'λ={lam}',
                'coverage': r['coverage_overall'],
                'width':   r['avg_width']
            })

    return rows


def main():
    print("\n" + "=" * 80)
    print("STEP 6:  ADAPTIVE CONFORMAL PREDICTION  (Rolling + EWMA)")
    print("=" * 80 + "\n")

    config  = ExperimentConfig()
    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    results_dir = Path("./results")
    figures_dir = Path("./figures")
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    horizons = config.forecast.horizons   # [10, 50, 100]
    alpha    = config.conformal.alpha     # 0.1


    model_path = "./models/best_model.pth"
    if not os.path.exists(model_path):
        print(f"ERROR: model not found at {model_path}")
        print("Run 'python main.py' first to train the model.")
        return
    model, ckpt = load_trained_model(model_path, config, device)
    print(f"Model loaded  (epoch={ckpt.get('epoch','?')}, "
          f"val_loss={ckpt.get('val_loss','?')})")


    train, cal, test, scaler = load_data_and_scaler("./data", config)

    raw = collect_rollout_data(model, cal, test, config, scaler, device)

    split_open_cov, split_closed_cov = compute_split_per_step(raw, horizons, alpha)

    print("\n" + "-" * 60)
    print("Running adaptive conformal experiment …")
    print("-" * 60)

    adaptive_results = run_adaptive_conformal_experiment(
        test_predictions_closed = raw['test_closed_predictions'],
        test_targets_closed     = raw['test_closed_targets'],
        cal_residuals           = raw['cal_residuals'],
        horizons                = horizons,
        rolling_window_sizes    = config.conformal.rolling_window_sizes,
        ewma_lambdas            = config.conformal.ewma_lambdas,
        alpha                   = alpha,
        update_frequency        = config.conformal.update_frequency,
        split_quantile          = raw['split_quantile']
    )

    pkl_path = results_dir / "adaptive_conformal_results.pkl"
    with open(pkl_path, 'wb') as f:
        pickle.dump({
            'adaptive': adaptive_results,
            'split_open_cov':   split_open_cov,
            'split_closed_cov': split_closed_cov,
            'raw_rollouts':     raw
        }, f)
    print(f"\n  Results pickled → {pkl_path}")

    import pandas as pd
    rows = build_summary_table(adaptive_results, split_open_cov,
                               split_closed_cov, horizons, config)
    df = pd.DataFrame(rows)
    csv_path = results_dir / "adaptive_summary_table.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Summary CSV   → {csv_path}\n")
    print(df.to_string(index=False))

    print("\n" + "-" * 60)
    print("Generating figures …")
    print("-" * 60)

    plot_fig6_1(split_open_cov, split_closed_cov, horizons,
                figures_dir / "fig6_1_coverage_degradation.png")

    plot_fig6_2(adaptive_results, split_closed_cov, horizons, config,
                figures_dir / "fig6_2_adaptive_vs_split.png")

    plot_fig6_3(adaptive_results, split_closed_cov, horizons, config,
                figures_dir / "fig6_3_coverage_width_tradeoff.png")

    plot_fig6_4(adaptive_results, horizons, config,
                figures_dir / "fig6_4_quantile_evolution.png")

    print("\n" + "=" * 80)
    print("STEP 6 COMPLETED")
    print("=" * 80)
    print(f"\n  {'h':>4} | {'Method':<8} | {'Param':<10} | {'Coverage':>8} | {'Width':>7}")
    print(f"  {'-'*4}-+-{'-'*8}-+-{'-'*10}-+-{'-'*8}-+-{'-'*7}")
    for _, row in df.iterrows():
        print(f"  {int(row['horizon']):>4} | {row['method']:<8} | {row['param']:<10} | "
              f"{row['coverage']:>8.4f} | {row['width']:>7.3f}")

    print(f"\n  Outputs:")
    print(f"    {pkl_path}")
    print(f"    {csv_path}")
    print(f"    figures/fig6_1 … fig6_4")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()