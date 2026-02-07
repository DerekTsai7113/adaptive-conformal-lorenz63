
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass

def compute_marginal_coverage(
    targets: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    mode: str = 'joint'
) -> float:

    # Flatten to (n_total, d)
    if targets.ndim == 3:
        n_samples, horizon, d = targets.shape
        targets = targets.reshape(-1, d)
        lower_bounds = lower_bounds.reshape(-1, d)
        upper_bounds = upper_bounds.reshape(-1, d)
    
    covered = (targets >= lower_bounds) & (targets <= upper_bounds)
    
    if mode == 'joint':
        joint_covered = np.all(covered, axis=-1)
        return float(np.mean(joint_covered))
    
    elif mode == 'per_dim':
        return float(np.mean(covered))
    
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'joint' or 'per_dim'.")


def compute_coverage_per_step(
    targets: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    mode: str = 'joint'
) -> np.ndarray:

    n_samples, horizon, d = targets.shape
    coverage_per_step = np.zeros(horizon)
    
    for s in range(horizon):
        coverage_per_step[s] = compute_marginal_coverage(
            targets[:, s, :],
            lower_bounds[:, s, :],
            upper_bounds[:, s, :],
            mode=mode
        )
    
    return coverage_per_step


def compute_interval_width(
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    aggregation: str = 'mean'
) -> float:

    widths = upper_bounds - lower_bounds
    
    if aggregation == 'mean':
        return float(np.mean(widths))
    elif aggregation == 'median':
        return float(np.median(widths))
    else:
        raise ValueError(f"Unknown aggregation: {aggregation}")


def compute_width_per_step(
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    aggregation: str = 'mean'
) -> np.ndarray:

    n_samples, horizon, d = lower_bounds.shape
    width_per_step = np.zeros(horizon)
    
    for s in range(horizon):
        width_per_step[s] = compute_interval_width(
            lower_bounds[:, s, :],
            upper_bounds[:, s, :],
            aggregation=aggregation
        )
    
    return width_per_step


@dataclass
class RegionalStats:
    region_id: Tuple[int, int]  # (i, j) grid indices
    x_range: Tuple[float, float]
    y_range: Tuple[float, float]
    n_samples: int
    coverage: float
    avg_width: float
    avg_residual: float


class SpatialGrid:

    
    def __init__(
        self,
        x_range: Tuple[float, float] = (-20.0, 20.0),
        y_range: Tuple[float, float] = (-30.0, 30.0),
        grid_size: int = 10
    ):

        self.x_range = x_range
        self.y_range = y_range
        self.grid_size = grid_size
        
        self.x_edges = np.linspace(x_range[0], x_range[1], grid_size + 1)
        self.y_edges = np.linspace(y_range[0], y_range[1], grid_size + 1)
        
        self.x_centers = (self.x_edges[:-1] + self.x_edges[1:]) / 2
        self.y_centers = (self.y_edges[:-1] + self.y_edges[1:]) / 2
    
    def assign_region(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:

        x = np.asarray(x).ravel()
        y = np.asarray(y).ravel()
        

        #[0, grid_size-1]
        i = np.digitize(x, self.x_edges) - 1
        j = np.digitize(y, self.y_edges) - 1
        
        #Handle out-of-bounds points
        i = np.clip(i, -1, self.grid_size - 1)
        j = np.clip(j, -1, self.grid_size - 1)
        
        mask = (i >= 0) & (i < self.grid_size) & (j >= 0) & (j < self.grid_size)
        i[~mask] = -1
        j[~mask] = -1
        
        return np.stack([i, j], axis=1)


def compute_regional_coverage(
    targets: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    grid: SpatialGrid,
    residuals: Optional[np.ndarray] = None,
    mode: str = 'joint',
    min_samples: int = 10
) -> Tuple[Dict[Tuple[int, int], RegionalStats], np.ndarray, np.ndarray]:

    # Flatten
    if targets.ndim == 3:
        n_samples, horizon, d = targets.shape
        targets = targets.reshape(-1, d)
        lower_bounds = lower_bounds.reshape(-1, d)
        upper_bounds = upper_bounds.reshape(-1, d)
        if residuals is not None:
            residuals = residuals.ravel()
    
    n_total = len(targets)
    
    x = targets[:, 0]
    y = targets[:, 1]
    
    region_indices = grid.assign_region(x, y)
    
    covered = (targets >= lower_bounds) & (targets <= upper_bounds)
    if mode == 'joint':
        covered_scalar = np.all(covered, axis=-1)
    else:
        covered_scalar = np.mean(covered, axis=-1)
    
    widths = upper_bounds - lower_bounds
    avg_width_per_sample = np.mean(widths, axis=-1)
    
    coverage_map = np.full((grid.grid_size, grid.grid_size), np.nan)
    count_map = np.zeros((grid.grid_size, grid.grid_size), dtype=int)
    regional_stats = {}
    
    for i in range(grid.grid_size):
        for j in range(grid.grid_size):
            mask = (region_indices[:, 0] == i) & (region_indices[:, 1] == j)
            n_region = np.sum(mask)
            
            count_map[i, j] = n_region
            
            if n_region >= min_samples:
                # Coverage
                region_coverage = float(np.mean(covered_scalar[mask]))
                coverage_map[i, j] = region_coverage
                
                # Width
                region_width = float(np.mean(avg_width_per_sample[mask]))
                
                # Residuals
                if residuals is not None:
                    region_residual = float(np.mean(residuals[mask]))
                else:
                    region_residual = np.nan
                
                regional_stats[(i, j)] = RegionalStats(
                    region_id=(i, j),
                    x_range=(grid.x_edges[i], grid.x_edges[i+1]),
                    y_range=(grid.y_edges[j], grid.y_edges[j+1]),
                    n_samples=n_region,
                    coverage=region_coverage,
                    avg_width=region_width,
                    avg_residual=region_residual
                )
    
    return regional_stats, coverage_map, count_map


def compute_comprehensive_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    quantiles_used: Optional[np.ndarray] = None,
    method_name: str = "unknown",
    grid: Optional[SpatialGrid] = None,
    compute_regional: bool = False
) -> Dict:

    n_samples, horizon, d = targets.shape
    
    # Point forecast
    errors = predictions - targets
    rmse_overall = float(np.sqrt(np.mean(errors ** 2)))
    rmse_per_step = np.sqrt(np.mean(errors ** 2, axis=(0, 2)))  # (horizon,)
    
    # Coverage
    coverage_joint = compute_marginal_coverage(targets, lower_bounds, upper_bounds, mode='joint')
    coverage_perdim = compute_marginal_coverage(targets, lower_bounds, upper_bounds, mode='per_dim')
    coverage_joint_per_step = compute_coverage_per_step(targets, lower_bounds, upper_bounds, mode='joint')
    coverage_perdim_per_step = compute_coverage_per_step(targets, lower_bounds, upper_bounds, mode='per_dim')
    
    # Width
    width_overall = compute_interval_width(lower_bounds, upper_bounds, aggregation='mean')
    width_median = compute_interval_width(lower_bounds, upper_bounds, aggregation='median')
    width_per_step = compute_width_per_step(lower_bounds, upper_bounds, aggregation='mean')
    
    # Assemble results
    results = {
        'method': method_name,
        'n_samples': n_samples,
        'horizon': horizon,
        'd': d,
        
        # Point forecast
        'rmse_overall': rmse_overall,
        'rmse_per_step': rmse_per_step.tolist(),
        
        # Coverage(joint)
        'coverage': coverage_joint,
        'coverage_per_step': coverage_joint_per_step.tolist(),
        
        # Coverage(per_dim)
        'coverage_perdim': coverage_perdim,
        'coverage_perdim_per_step': coverage_perdim_per_step.tolist(),
        
        # Width
        'width': width_overall,
        'width_median': width_median,
        'width_per_step': width_per_step.tolist(),
        
        # Efficiency metric
        'efficiency': width_overall / coverage_joint if coverage_joint > 0 else np.inf,
    }
    
    if quantiles_used is not None:
        results['quantile_mean'] = float(np.mean(quantiles_used))
        results['quantile_std'] = float(np.std(quantiles_used))
        results['quantile_per_step'] = np.mean(quantiles_used, axis=0).tolist()
    
    # Regional analysis
    if compute_regional and grid is not None:
        final_targets = targets[:, -1, :]
        final_lower = lower_bounds[:, -1, :]
        final_upper = upper_bounds[:, -1, :]
        
        regional_stats, coverage_map, count_map = compute_regional_coverage(
            final_targets, final_lower, final_upper, grid, mode='joint'
        )
        
        results['regional'] = {
            'coverage_map': coverage_map.tolist(),
            'count_map': count_map.tolist(),
            'n_regions_active': len(regional_stats),
            'regional_stats': {
                str(k): {
                    'coverage': v.coverage,
                    'n_samples': v.n_samples,
                    'avg_width': v.avg_width
                }
                for k, v in regional_stats.items()
            }
        }
    
    return results


def compare_methods(
    results_list: List[Dict],
    metric: str = 'coverage',
    sort_by: Optional[str] = None
) -> None:

    if not results_list:
        print("No results to compare.")
        return
    
    # Sort if requested
    if sort_by and sort_by in results_list[0]:
        results_list = sorted(results_list, key=lambda x: x[sort_by], reverse=True)
    
    # Print header
    print("\n" + "=" * 80)
    print(f"{'Method':<30} | {'Coverage':>10} | {'Width':>10} | {'RMSE':>10} | {'Efficiency':>10}")
    print("-" * 80)
    
    # Print each method
    for res in results_list:
        method = res['method']
        coverage = res['coverage']
        width = res['width']
        rmse = res['rmse_overall']
        efficiency = res['efficiency']
        
        print(f"{method:<30} | {coverage:>10.4f} | {width:>10.4f} | {rmse:>10.4f} | {efficiency:>10.4f}")
    
    print("=" * 80 + "\n")


if __name__ == "__main__":
    print("Testing metrics.py")
    print("=" * 60)
    
    np.random.seed(42)
    n_samples, horizon, d = 100, 50, 3
    
    targets = np.random.randn(n_samples, horizon, d)
    predictions = targets + np.random.randn(n_samples, horizon, d) * 0.1
    
    quantile = 1.96  # ~95% coverage
    lower_bounds = predictions - quantile
    upper_bounds = predictions + quantile
    
    print("\n1. Testing marginal coverage...")
    coverage_joint = compute_marginal_coverage(targets, lower_bounds, upper_bounds, mode='joint')
    coverage_perdim = compute_marginal_coverage(targets, lower_bounds, upper_bounds, mode='per_dim')
    print(f"   Joint coverage: {coverage_joint:.4f}")
    print(f"   Per-dim coverage: {coverage_perdim:.4f}")
    
    print("\n2. Testing interval width...")
    width = compute_interval_width(lower_bounds, upper_bounds)
    print(f"   Average width: {width:.4f}")
    
    print("\n3. Testing regional analysis...")
    grid = SpatialGrid(x_range=(-3, 3), y_range=(-3, 3), grid_size=5)
    
    regional_stats, coverage_map, count_map = compute_regional_coverage(
        targets[:, 0, :], lower_bounds[:, 0, :], upper_bounds[:, 0, :], grid
    )
    print(f"   Active regions: {len(regional_stats)}")
    print(f"   Coverage map shape: {coverage_map.shape}")
    print(f"   Non-empty cells: {np.sum(~np.isnan(coverage_map))}")
    
    print("\n4. Testing comprehensive metrics...")
    metrics = compute_comprehensive_metrics(
        targets, predictions, lower_bounds, upper_bounds,
        method_name="Test Method",
        grid=grid,
        compute_regional=True
    )
    print(f"   Method: {metrics['method']}")
    print(f"   Coverage: {metrics['coverage']:.4f}")
    print(f"   Width: {metrics['width']:.4f}")
    print(f"   RMSE: {metrics['rmse_overall']:.4f}")
    print(f"   Efficiency: {metrics['efficiency']:.4f}")
    
    print("\n" + "=" * 60)
    print("All tests passed!")