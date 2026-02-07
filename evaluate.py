"""
Open-loop and closed-loop rollout evaluation
Split conformal prediction
"""

import numpy as np
import torch
from typing import Dict, Optional, List
import logging


def rollout_open_loop(
    model,
    true_series: np.ndarray,
    start_t: int,
    horizon: int,
    window_size: int,
    scaler=None,
    device=None
) -> np.ndarray:

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model.eval()
    predictions = []
    
    with torch.no_grad():
        for s in range(horizon):
            # Get window ending at t+s
            window_start = start_t + s - window_size + 1
            window_end = start_t + s + 1
            
            if window_end > len(true_series):
                break
                
            window = true_series[window_start:window_end].copy()  
            
           
            if scaler is not None:
                window = scaler.transform(window)
            
            window_tensor = torch.FloatTensor(window).unsqueeze(0).to(device)  # (1, window_size, d)
            
            pred = model(window_tensor).cpu().numpy().squeeze()  # (d,)
            
            if scaler is not None:
                pred = scaler.inverse_transform(pred.reshape(1, -1)).squeeze()
            
            predictions.append(pred)
    
    return np.array(predictions) 


def rollout_closed_loop(
    model,
    true_series: np.ndarray,
    start_t: int,
    horizon: int,
    window_size: int,
    scaler=None,
    device=None
) -> np.ndarray:

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model.eval()
    predictions = []
    
    # Initialize window with TRUE history before t
    window = true_series[start_t - window_size + 1:start_t + 1].copy()  # shape: (window_size, d)
    
    with torch.no_grad():
        for s in range(horizon):
            # Apply scaling
            if scaler is not None:
                window_scaled = scaler.transform(window)
            else:
                window_scaled = window
            
            # Convert to tensor and add batch dimension
            window_tensor = torch.FloatTensor(window_scaled).unsqueeze(0).to(device) 
            
            pred = model(window_tensor).cpu().numpy().squeeze()
            
            if scaler is not None:
                pred_unscaled = scaler.inverse_transform(pred.reshape(1, -1)).squeeze()
            else:
                pred_unscaled = pred
            
            predictions.append(pred_unscaled)
            
            # Update window:remove oldest, append prediction
            window = np.vstack([window[1:], pred_unscaled.reshape(1, -1)])
    
    return np.array(predictions)


def evaluate_rollout(
    model,
    series: np.ndarray,
    start_indices: np.ndarray,
    horizon: int,
    window_size: int,
    rollout_mode: str = 'open',
    scaler=None,
    device=None,
    logger=None
) -> Dict:

    if logger:
        logger.info(f"Evaluating {rollout_mode}-loop rollout with horizon={horizon}")
    
    rollout_fn = rollout_open_loop if rollout_mode == 'open' else rollout_closed_loop
    
    all_predictions = []
    all_targets = []
    
    for i, start_t in enumerate(start_indices):
        if start_t + horizon > len(series):
            continue
            
        preds = rollout_fn(
            model=model,
            true_series=series,
            start_t=start_t,
            horizon=horizon,
            window_size=window_size,
            scaler=scaler,
            device=device
        )
        
        targets = series[start_t + 1:start_t + 1 + len(preds)]
        
        if len(preds) == horizon: 
            all_predictions.append(preds)
            all_targets.append(targets)
        
        if logger and (i + 1) % 100 == 0:
            logger.info(f"  Completed {i+1}/{len(start_indices)} rollouts")
    
    all_predictions = np.array(all_predictions)  # (n_starts, horizon, d)
    all_targets = np.array(all_targets) 
    
    errors = all_predictions - all_targets 
    
    rmse_per_step = np.sqrt(np.mean(errors ** 2, axis=(0, 2)))  
    
    rmse_overall = np.sqrt(np.mean(errors ** 2))
    
    if logger:
        logger.info(f"  Completed {len(all_predictions)} rollouts")
        logger.info(f"  Overall RMSE: {rmse_overall:.6f}")
        logger.info(f"  RMSE at h=1: {rmse_per_step[0]:.6f}")
        logger.info(f"  RMSE at h={horizon}: {rmse_per_step[-1]:.6f}")
    
    return {
        'predictions': all_predictions,
        'targets': all_targets,
        'errors': errors,
        'rmse_per_step': rmse_per_step,
        'rmse_overall': rmse_overall,
        'n_rollouts': len(all_predictions)
    }



def compute_residuals(
    predictions: np.ndarray,
    targets: np.ndarray,
    mode: str = 'euclidean'
) -> np.ndarray:

    if mode == 'euclidean':
        if predictions.ndim == 2:
            residuals = np.linalg.norm(predictions - targets, axis=1)
        else:
            residuals = np.linalg.norm(predictions - targets, axis=2)
    elif mode == 'per_dim':
        residuals = np.abs(predictions - targets)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    return residuals


def compute_conformal_quantile(
    residuals: np.ndarray,
    alpha: float = 0.1
) -> float:
    n = len(residuals)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(q_level, 1.0)  # Cap at 1.0
    
    quantile = np.quantile(residuals, q_level)
    return quantile


def apply_conformal_interval(
    predictions: np.ndarray,
    quantile: float,
    mode: str = 'box'
) -> tuple:
    if mode == 'box':
        lower = predictions - quantile
        upper = predictions + quantile
        return lower, upper
    elif mode == 'ball':
        # For ball: ||y - ŷ|| <= q (not returning bounds, but the constraint)
        return predictions, quantile
    else:
        raise ValueError(f"Unknown mode: {mode}")


def compute_coverage(
    targets: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    mode: str = 'per_dim'
) -> float:
    if mode == 'per_dim':
        covered = (targets >= lower_bounds) & (targets <= upper_bounds)
        coverage = np.mean(covered)
    elif mode == 'joint':
        if targets.ndim == 2:
            covered_per_dim = (targets >= lower_bounds) & (targets <= upper_bounds)  # (N, d)
            all_covered = np.all(covered_per_dim, axis=1)  # (N,)
        else:
            # (N, horizon, d)
            covered_per_dim = (targets >= lower_bounds) & (targets <= upper_bounds)  # (N, horizon, d)
            all_covered = np.all(covered_per_dim, axis=2)  # (N, horizon)
        coverage = np.mean(all_covered)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    return coverage


def compute_interval_width(
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    mode: str = 'average'
) -> float:
    widths = upper_bounds - lower_bounds
    
    if mode == 'average':
        return np.mean(widths)
    elif mode == 'median':
        return np.median(widths)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def split_conformal_prediction(
    cal_predictions: np.ndarray,
    cal_targets: np.ndarray,
    test_predictions: np.ndarray,
    test_targets: np.ndarray,
    alpha: float = 0.1,
    residual_mode: str = 'euclidean',
    interval_mode: str = 'box',
    coverage_mode: str = 'per_dim',
    logger=None
) -> Dict:

    if logger:
        logger.info(f"Running split conformal prediction (α={alpha})")
        logger.info(f"  Calibration set size: {len(cal_predictions)}")
        logger.info(f"  Test set size: {len(test_predictions)}")
    
    # Step 1:Compute calibration residuals
    cal_residuals = compute_residuals(cal_predictions, cal_targets, mode=residual_mode)
    
    if logger:
        logger.info(f"  Calibration residuals: mean={np.mean(cal_residuals):.4f}, "
                   f"median={np.median(cal_residuals):.4f}")

    if residual_mode == 'euclidean':
        # Step 2: Compute quantile
        quantile = compute_conformal_quantile(cal_residuals.flatten(), alpha)
        
        # Step 3: Apply to test set
        lower, upper = apply_conformal_interval(test_predictions, quantile, mode=interval_mode)
    else:
        # Per-dimension quantiles
        if cal_residuals.ndim == 2:
            d = cal_residuals.shape[1]
            quantiles = np.array([compute_conformal_quantile(cal_residuals[:, i], alpha) for i in range(d)])
        else:
            # (n_cal, horizon, d)
            d = cal_residuals.shape[2]
            quantiles = np.array([compute_conformal_quantile(cal_residuals[:, :, i].flatten(), alpha) for i in range(d)])
        
        lower = test_predictions - quantiles
        upper = test_predictions + quantiles
        quantile = np.mean(quantiles)
    
    # Step 4:Evaluate coverage
    coverage = compute_coverage(test_targets, lower, upper, mode=coverage_mode)
    
    width = compute_interval_width(lower, upper, mode='average')
    
    if logger:
        logger.info(f"  Quantile q_(1-alpha): {quantile:.4f}")
        logger.info(f"  Empirical coverage: {coverage:.4f} (target: {1-alpha:.4f})")
        logger.info(f"  Average interval width: {width:.4f}")
    
    return {
        'coverage': coverage,
        'width': width,
        'quantile': quantile,
        'lower_bounds': lower,
        'upper_bounds': upper,
        'cal_residuals': cal_residuals
    }


def run_rollout_conformal_experiment(
    model,
    cal_series: np.ndarray,
    test_series: np.ndarray,
    window_size: int,
    horizons: List[int],
    alpha: float = 0.1,
    scaler=None,
    device=None,
    logger=None
) -> Dict:
    results = {}
    max_h = max(horizons)

    cal_starts  = np.arange(window_size, len(cal_series)  - max_h, 10)
    test_starts = np.arange(window_size, len(test_series) - max_h, 10)

    if logger:
        logger.info(f"\n--- Running rollouts at max horizon h={max_h} ---")
        logger.info(f"  Cal starts: {len(cal_starts)} | Test starts: {len(test_starts)}")

    if logger:
        logger.info("\n  [Cal] Open-loop rollout ...")
    cal_open = evaluate_rollout(
        model=model, series=cal_series, start_indices=cal_starts,
        horizon=max_h, window_size=window_size, rollout_mode='open',
        scaler=scaler, device=device, logger=logger
    )

    if logger:
        logger.info("\n  [Test] Open-loop rollout ...")
    test_open = evaluate_rollout(
        model=model, series=test_series, start_indices=test_starts,
        horizon=max_h, window_size=window_size, rollout_mode='open',
        scaler=scaler, device=device, logger=logger
    )

    if logger:
        logger.info("\n  [Test] Closed-loop rollout ...")
    test_closed = evaluate_rollout(
        model=model, series=test_series, start_indices=test_starts,
        horizon=max_h, window_size=window_size, rollout_mode='closed',
        scaler=scaler, device=device, logger=logger
    )

    cal_preds_0  = cal_open['predictions'][:, 0, :]   # (n_cal, 3)
    cal_targets_0 = cal_open['targets'][:, 0, :]

    cal_residuals = compute_residuals(cal_preds_0, cal_targets_0, mode='euclidean')
    quantile      = compute_conformal_quantile(cal_residuals, alpha)

    if logger:
        logger.info(f"\n--- Conformal Calibration (open-loop step-0) ---")
        logger.info(f"  n_cal = {len(cal_residuals)}")
        logger.info(f"  Residual: mean={np.mean(cal_residuals):.4f}, "
                    f"median={np.median(cal_residuals):.4f}")
        logger.info(f"  Quantile q_(1-alpha={alpha}): {quantile:.4f}")

    for h in horizons:
        if logger:
            logger.info(f"\n{'='*60}")
            logger.info(f"  HORIZON h = {h}")
            logger.info(f"{'='*60}")

        open_preds   = test_open['predictions'][:, :h, :]    # (n, h, 3)
        open_targets = test_open['targets'][:, :h, :]
        cl_preds     = test_closed['predictions'][:, :h, :]
        cl_targets   = test_closed['targets'][:, :h, :]

        open_lo, open_hi = apply_conformal_interval(open_preds, quantile)
        cl_lo,   cl_hi   = apply_conformal_interval(cl_preds,   quantile)

        open_cov_joint   = np.array([
            compute_coverage(open_targets[:, s, :],
                             open_lo[:, s, :], open_hi[:, s, :], mode='joint')
            for s in range(h)
        ])
        cl_cov_joint = np.array([
            compute_coverage(cl_targets[:, s, :],
                             cl_lo[:, s, :], cl_hi[:, s, :], mode='joint')
            for s in range(h)
        ])

        open_cov_perdim  = np.array([
            compute_coverage(open_targets[:, s, :],
                             open_lo[:, s, :], open_hi[:, s, :], mode='per_dim')
            for s in range(h)
        ])
        cl_cov_perdim = np.array([
            compute_coverage(cl_targets[:, s, :],
                             cl_lo[:, s, :], cl_hi[:, s, :], mode='per_dim')
            for s in range(h)
        ])

        open_cov_overall   = float(np.mean(open_cov_joint))
        cl_cov_overall     = float(np.mean(cl_cov_joint))
        open_width         = float(compute_interval_width(open_lo, open_hi))
        cl_width           = float(compute_interval_width(cl_lo,   cl_hi))

        open_rmse          = float(np.sqrt(np.mean((open_preds - open_targets)**2)))
        cl_rmse            = float(np.sqrt(np.mean((cl_preds   - cl_targets)**2)))

        open_rmse_steps = np.sqrt(np.mean((open_preds - open_targets)**2, axis=(0, 2)))
        cl_rmse_steps   = np.sqrt(np.mean((cl_preds   - cl_targets)**2,   axis=(0, 2)))

        results[h] = {
            'open': {
                'rollout': {
                    'rmse_overall':  open_rmse,
                    'rmse_per_step': open_rmse_steps,
                },
                'conformal': {
                    'coverage':              open_cov_overall,          
                    'coverage_per_step':     open_cov_joint,           
                    'coverage_perdim':       float(np.mean(open_cov_perdim)),
                    'coverage_perdim_steps': open_cov_perdim,
                    'width':                 open_width,
                    'quantile':              quantile,
                }
            },
            'closed': {
                'rollout': {
                    'rmse_overall':  cl_rmse,
                    'rmse_per_step': cl_rmse_steps,
                },
                'conformal': {
                    'coverage':              cl_cov_overall,            
                    'coverage_per_step':     cl_cov_joint,          
                    'coverage_perdim':       float(np.mean(cl_cov_perdim)),
                    'coverage_perdim_steps': cl_cov_perdim,
                    'width':                 cl_width,
                    'quantile':              quantile,
                }
            }
        }

      
        if logger:
            logger.info(f"\n  {'Mode':<10} | {'RMSE':>8} | {'Cov(joint)':>10} | {'Cov(perdim)':>11} | {'Width':>8}")
            logger.info(f"  {'-'*10}-+-{'-'*8}-+-{'-'*10}-+-{'-'*11}-+-{'-'*8}")
            logger.info(f"  {'Open':<10} | {open_rmse:>8.4f} | {open_cov_overall:>10.4f} | "
                        f"{float(np.mean(open_cov_perdim)):>11.4f} | {open_width:>8.4f}")
            logger.info(f"  {'Closed':<10} | {cl_rmse:>8.4f} | {cl_cov_overall:>10.4f} | "
                        f"{float(np.mean(cl_cov_perdim)):>11.4f} | {cl_width:>8.4f}")
            logger.info(f"\n  Coverage degradation (joint, open - closed): "
                        f"{open_cov_overall - cl_cov_overall:.4f}")

            key_steps = sorted(set([0, h//4, h//2, 3*h//4, h-1]))
            logger.info(f"\n  Per-step coverage (joint):")
            logger.info(f"  {'Step':>5} | {'Open_j':>8} | {'Closed_j':>8} | "
                        f"{'Open_pd':>8} | {'Closed_pd':>9} | "
                        f"{'RMSE_o':>8} | {'RMSE_c':>8}")
            logger.info(f"  {'-'*5}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*9}-+-{'-'*8}-+-{'-'*8}")
            for s in key_steps:
                logger.info(f"  {s+1:>5} | {open_cov_joint[s]:>8.4f} | "
                            f"{cl_cov_joint[s]:>8.4f} | "
                            f"{open_cov_perdim[s]:>8.4f} | "
                            f"{cl_cov_perdim[s]:>9.4f} | "
                            f"{open_rmse_steps[s]:>8.4f} | "
                            f"{cl_rmse_steps[s]:>8.4f}")

    return results


if __name__ == "__main__":
    """Test evaluation functions"""
    print("Testing evaluation functions")
    print("=" * 60)
    
    print("\n1. Testing conformal prediction functions...")
    preds = np.random.randn(100, 3)
    targets = np.random.randn(100, 3)
    
    residuals = compute_residuals(preds, targets, mode='euclidean')
    print(f"   Residuals shape: {residuals.shape}")
    print(f"   Mean residual: {np.mean(residuals):.4f}")
    
    quantile = compute_conformal_quantile(residuals, alpha=0.1)
    print(f"   90% quantile: {quantile:.4f}")
    
    lower, upper = apply_conformal_interval(preds, quantile, mode='box')
    coverage = compute_coverage(targets, lower, upper, mode='per_dim')
    print(f"   Empirical coverage: {coverage:.4f}")
    
    print("\n" + "=" * 60)
    print("Tests completed!")