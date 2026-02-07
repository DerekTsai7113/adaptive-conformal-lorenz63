
import numpy as np
from typing import Dict, List, Optional



def compute_conformal_quantile(residuals: np.ndarray, alpha: float = 0.1) -> float:

    n       = len(residuals)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(q_level, 1.0)
    return float(np.quantile(residuals, q_level))



class RollingBuffer:

    def __init__(self, window_size: int):
        self.W: int = window_size
        self._buf: List[float] = []          # oldest → newest

    # ------------------------------------------------------------------
    def initialize(self, residuals: np.ndarray) -> None:

        arr = np.asarray(residuals).ravel()
        if len(arr) >= self.W:
            self._buf = list(arr[-self.W:])
        else:
            self._buf = list(arr)        

    def push(self, residual: float) -> None:
        self._buf.append(float(residual))
        if len(self._buf) > self.W:
            self._buf.pop(0)

    def get_residuals(self) -> np.ndarray:
        return np.array(self._buf, dtype=float)

    def __len__(self) -> int:
        return len(self._buf)


class EWMAWeights:
    def __init__(self, lam: float, max_history: int = 500):
        self.lam = lam
        self.max_history = max_history
        self._hist: List[float] = []     

    def initialize(self, residuals: np.ndarray) -> None:
        arr = np.asarray(residuals).ravel()
        if len(arr) >= self.max_history:
            self._hist = list(arr[-self.max_history:])
        else:
            self._hist = list(arr)

    def push(self, residual: float) -> None:
        self._hist.append(float(residual))
        if len(self._hist) > self.max_history:
            self._hist = self._hist[-self.max_history:]

    def get_weights(self) -> np.ndarray:
        n = len(self._hist)
        exponents = np.arange(n, 0, -1) 
        return self.lam ** exponents

    def get_residuals(self) -> np.ndarray:
        return np.array(self._hist, dtype=float)

    def __len__(self) -> int:
        return len(self._hist)



def compute_weighted_quantile(
    values:  np.ndarray,
    weights: np.ndarray,
    alpha:   float = 0.1
) -> float:
   
    values  = np.asarray(values,  dtype=float).ravel()
    weights = np.asarray(weights, dtype=float).ravel()

    # normalise
    weights = weights / weights.sum()

    # sort ascending by value
    order          = np.argsort(values)
    sorted_values  = values[order]
    sorted_weights = weights[order]

    # walk cumulative weight; first index where cum_w ≥ 1-α
    cum_w = np.cumsum(sorted_weights)
    idx   = np.searchsorted(cum_w, 1.0 - alpha)
    idx   = min(idx, len(sorted_values) - 1)     # clamp

    return float(sorted_values[idx])


def run_adaptive_rolling(
    test_predictions: np.ndarray,
    test_targets:     np.ndarray,
    cal_residuals:    np.ndarray,
    window_size:      int,
    alpha:            float = 0.1,
    update_frequency: int   = 5
) -> Dict:

    n_starts, h, d = test_predictions.shape

    buf = RollingBuffer(window_size)
    buf.initialize(cal_residuals)

    covered            = np.zeros((n_starts, h), dtype=bool)
    quantiles_used     = np.zeros((n_starts, h))
    residuals_observed = np.zeros((n_starts, h))

    current_q          = compute_conformal_quantile(buf.get_residuals(), alpha)
    steps_since_update = 0

    for i in range(n_starts):
        for s in range(h):
            pred   = test_predictions[i, s, :]   # (d,)
            target = test_targets[i, s, :]       # (d,)

            quantiles_used[i, s] = current_q

            lo = pred   - current_q
            hi = pred   + current_q
            covered[i, s] = bool(np.all((target >= lo) & (target <= hi)))

            R = float(np.linalg.norm(target - pred))
            residuals_observed[i, s] = R

            buf.push(R)
            steps_since_update += 1

            if steps_since_update >= update_frequency:
                current_q          = compute_conformal_quantile(
                                         buf.get_residuals(), alpha)
                steps_since_update = 0

    coverage_per_step  = np.mean(covered, axis=0)               
    coverage_overall   = float(np.mean(covered))
    avg_width          = float(2.0 * np.mean(quantiles_used))    
    quantile_per_step  = np.mean(quantiles_used, axis=0)        

    return {
        'coverage_overall':  coverage_overall,
        'coverage_per_step': coverage_per_step,
        'avg_width':         avg_width,
        'quantiles_used':    quantiles_used,
        'quantile_per_step': quantile_per_step,
        'residuals':         residuals_observed,
        'covered':           covered,
        'method':            'rolling',
        'window_size':       window_size,
        'alpha':             alpha
    }


def run_adaptive_ewma(
    test_predictions: np.ndarray,
    test_targets:     np.ndarray,
    cal_residuals:    np.ndarray,
    lam:              float,
    alpha:            float = 0.1,
    update_frequency: int   = 5,
    max_history:      int   = 500
) -> Dict:

    n_starts, h, d = test_predictions.shape


    ewma = EWMAWeights(lam=lam, max_history=max_history)
    ewma.initialize(cal_residuals)

    covered            = np.zeros((n_starts, h), dtype=bool)
    quantiles_used     = np.zeros((n_starts, h))
    residuals_observed = np.zeros((n_starts, h))

    current_q          = compute_weighted_quantile(
                             ewma.get_residuals(), ewma.get_weights(), alpha)
    steps_since_update = 0


    for i in range(n_starts):
        for s in range(h):
            pred   = test_predictions[i, s, :]
            target = test_targets[i, s, :]

            quantiles_used[i, s] = current_q

            # joint coverage
            lo = pred   - current_q
            hi = pred   + current_q
            covered[i, s] = bool(np.all((target >= lo) & (target <= hi)))

            # observe-residual-update history
            R = float(np.linalg.norm(target - pred))
            residuals_observed[i, s] = R
            ewma.push(R)
            steps_since_update += 1

            if steps_since_update >= update_frequency:
                current_q = compute_weighted_quantile(
                    ewma.get_residuals(), ewma.get_weights(), alpha
                )
                steps_since_update = 0

    coverage_per_step  = np.mean(covered, axis=0)
    coverage_overall   = float(np.mean(covered))
    avg_width          = float(2.0 * np.mean(quantiles_used))
    quantile_per_step  = np.mean(quantiles_used, axis=0)

    return {
        'coverage_overall':  coverage_overall,
        'coverage_per_step': coverage_per_step,
        'avg_width':         avg_width,
        'quantiles_used':    quantiles_used,
        'quantile_per_step': quantile_per_step,
        'residuals':         residuals_observed,
        'covered':           covered,
        'method':            'ewma',
        'lambda':            lam,
        'alpha':             alpha,
        'max_history':       max_history
    }




def run_adaptive_conformal_experiment(
    test_predictions_closed: np.ndarray,
    test_targets_closed:     np.ndarray,
    cal_residuals:           np.ndarray,
    horizons:                List[int],
    rolling_window_sizes:    List[int],
    ewma_lambdas:            List[float],
    alpha:                   float = 0.1,
    update_frequency:        int   = 5,
    split_quantile:          Optional[float] = None
) -> Dict:

    results: Dict = {}

    for h in horizons:
        print(f"\n  === Adaptive Conformal: h={h} ===")

        preds   = test_predictions_closed[:, :h, :]
        targets = test_targets_closed[:, :h, :]

        results[h] = {
            'rolling':        {},
            'ewma':           {},
            'split_quantile': split_quantile
        }

        print(f"    Rolling window  (W = {rolling_window_sizes}) …")
        for W in rolling_window_sizes:
            res = run_adaptive_rolling(
                test_predictions=preds,
                test_targets=targets,
                cal_residuals=cal_residuals,
                window_size=W,
                alpha=alpha,
                update_frequency=update_frequency
            )
            results[h]['rolling'][W] = res
            print(f"      W={W:>4d}: coverage={res['coverage_overall']:.4f}  "
                  f"width={res['avg_width']:.4f}")

        print(f"    EWMA  (λ = {ewma_lambdas}) …")
        for lam in ewma_lambdas:
            res = run_adaptive_ewma(
                test_predictions=preds,
                test_targets=targets,
                cal_residuals=cal_residuals,
                lam=lam,
                alpha=alpha,
                update_frequency=update_frequency
            )
            results[h]['ewma'][lam] = res
            print(f"      λ={lam:.2f}: coverage={res['coverage_overall']:.4f}  "
                  f"width={res['avg_width']:.4f}")

    return results