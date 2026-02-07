
import numpy as np
from typing import Tuple, Optional
from lorenz63 import Lorenz63Params, rk4_step


class ExtendedKalmanFilter:

    def __init__(
        self,
        params: Lorenz63Params,
        dt: float = 0.01,
        process_noise_std: float = 1e-4,
        observation_noise_std: float = 1.0
    ):

        self.params = params
        self.dt = dt
        
        self.n = 3
        
        self.Q = np.eye(self.n) * (process_noise_std ** 2) 
        self.R = np.eye(self.n) * (observation_noise_std ** 2)  
        
        self.x = None 
        self.P = None 
    
    def initialize(self, x0: np.ndarray, P0: Optional[np.ndarray] = None):

        self.x = x0.copy()
        self.P = P0.copy() if P0 is not None else np.eye(self.n) * 0.01
    
    def compute_jacobian(self, x: np.ndarray) -> np.ndarray:

        σ = self.params.sigma
        ρ = self.params.rho
        β = self.params.beta
        
        x_val, y_val, z_val = x
        
        F = np.array([
            [-σ,     σ,      0],
            [ρ - z_val, -1,  -x_val],
            [y_val,  x_val, -β]
        ])
        
        return F
    
    def predict(self) -> Tuple[np.ndarray, np.ndarray]:
        self.x = rk4_step(
            self._lorenz_derivative,
            self.x,
            self.dt,
            self.params
        )

        F = self.compute_jacobian(self.x)
        
        Phi = np.eye(self.n) + F * self.dt
        

        self.P = Phi @ self.P @ Phi.T + self.Q
        
        return self.x.copy(), self.P.copy()
    
    def update(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:

        H = np.eye(self.n)
        
        S = H @ self.P @ H.T + self.R
        
        K = self.P @ H.T @ np.linalg.inv(S)
        
        innovation = z - self.x
        
        self.x = self.x + K @ innovation

        I_KH = np.eye(self.n) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        
        return self.x.copy(), self.P.copy()
    
    def _lorenz_derivative(self, state: np.ndarray, params: Optional[Lorenz63Params] = None) -> np.ndarray:

        if params is None:
            params = self.params
            
        x, y, z = state
        σ = params.sigma
        ρ = params.rho
        β = params.beta
        
        return np.array([
            σ * (y - x),
            x * (ρ - z) - y,
            x * y - β * z
        ])
    
    def get_prediction_interval(self, confidence: float = 0.90, include_observation_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:

        from scipy.stats import norm
        
        z_alpha = norm.ppf((1 + confidence) / 2)
        
        # Variance of prediction
        if include_observation_noise:
            predictive_cov = self.P + self.R
        else:
            predictive_cov = self.P
        
        std = np.sqrt(np.diag(predictive_cov))
        
        lower = self.x - z_alpha * std
        upper = self.x + z_alpha * std
        
        return lower, upper


def run_ekf_forecast(
    ekf: ExtendedKalmanFilter,
    observations: np.ndarray,
    start_t: int,
    horizon: int,
    confidence: float = 0.90
) -> dict:

    P0 = np.eye(3) * 0.01  # Small initial uncertainty
    ekf.initialize(observations[start_t], P0)
    
    predictions = []
    lower_bounds = []
    upper_bounds = []
    covariances = []
    
    for h in range(horizon):
        # Predict next state
        x_pred, P_pred = ekf.predict()
        
        lower, upper = ekf.get_prediction_interval(confidence, include_observation_noise=True)
        
        predictions.append(x_pred)
        lower_bounds.append(lower)
        upper_bounds.append(upper)
        covariances.append(P_pred)
        

    return {
        'predictions': np.array(predictions),
        'lower_bounds': np.array(lower_bounds),
        'upper_bounds': np.array(upper_bounds),
        'covariances': np.array(covariances)
    }


def run_ekf_with_assimilation(
    ekf: ExtendedKalmanFilter,
    observations: np.ndarray,
    start_t: int,
    horizon: int,
    assimilation_window: int,
    confidence: float = 0.90
) -> dict:

    # Step 1: Run filteringto get analysis at start_t
    assim_start = max(0, start_t - assimilation_window)
    
    # Initialize
    P0 = np.eye(3) * 0.1 
    ekf.initialize(observations[assim_start], P0)
    
    # Assimilation loop
    for t in range(assim_start, start_t):
        ekf.predict()
        
        # Update with observation
        ekf.update(observations[t + 1])
    
    # analysis state at start_t
    analysis_state = ekf.x.copy()
    analysis_cov = ekf.P.copy()
    
    # Step 2: Forecast h steps
    predictions = []
    lower_bounds = []
    upper_bounds = []
    covariances = []
    
    for h in range(horizon):
        # Predict next state
        x_pred, P_pred = ekf.predict()
        
        # Get prediction interval
        lower, upper = ekf.get_prediction_interval(confidence, include_observation_noise=True)
        
        predictions.append(x_pred)
        lower_bounds.append(lower)
        upper_bounds.append(upper)
        covariances.append(P_pred)
        
    
    return {
        'predictions': np.array(predictions),
        'lower_bounds': np.array(lower_bounds),
        'upper_bounds': np.array(upper_bounds),
        'covariances': np.array(covariances),
        'analysis_state': analysis_state,
        'analysis_cov': analysis_cov
    }


def evaluate_ekf_coverage(
    ekf: ExtendedKalmanFilter,
    series: np.ndarray,
    start_indices: np.ndarray,
    horizon: int,
    confidence: float = 0.90,
    use_assimilation: bool = True,
    assimilation_window: int = 50
) -> dict:

    all_predictions = []
    all_lower = []
    all_upper = []
    all_targets = []
    
    for start_t in start_indices:
        if start_t + horizon + 1 > len(series):
            continue
        
        # Create FRESH EKF instance for this rollout
        ekf_instance = ExtendedKalmanFilter(
            params=ekf.params,
            dt=ekf.dt,
            process_noise_std=np.sqrt(ekf.Q[0, 0]),  # Extract from Q
            observation_noise_std=np.sqrt(ekf.R[0, 0])  # Extract from R
        )
        
        # Run EKF forecast
        if use_assimilation:
            result = run_ekf_with_assimilation(
                ekf_instance, series, start_t, horizon, 
                assimilation_window, confidence
            )
        else:
            result = run_ekf_forecast(
                ekf_instance, series, start_t, horizon, confidence
            )
        
        # True values
        targets = series[start_t + 1:start_t + 1 + horizon]
        
        all_predictions.append(result['predictions'])
        all_lower.append(result['lower_bounds'])
        all_upper.append(result['upper_bounds'])
        all_targets.append(targets)
    
    predictions = np.array(all_predictions)  # (n_starts, horizon, 3)
    lower = np.array(all_lower)
    upper = np.array(all_upper)
    targets = np.array(all_targets)
    
    # Compute coverage
    covered = (targets >= lower) & (targets <= upper)
    
    # Joint coverage
    joint_coverage = np.all(covered, axis=2)
    coverage_per_step = np.mean(joint_coverage, axis=0)
    coverage_overall = np.mean(joint_coverage)
    
    # Per-dimension coverage
    perdim_coverage = np.mean(covered)
    
    # Interval width
    widths = upper - lower
    avg_width = np.mean(widths)
    
    # RMSE
    errors = predictions - targets
    rmse_overall = np.sqrt(np.mean(errors ** 2))
    rmse_per_step = np.sqrt(np.mean(errors ** 2, axis=(0, 2)))
    
    if rmse_overall < 1e-6:
        import warnings
        warnings.warn(
            f"WARNING: RMSE = {rmse_overall:.6f} is suspiciously low. "
            f"This might indicate a bug in the prediction logic or data loading."
        )
    
    return {
        'coverage_overall': float(coverage_overall),
        'coverage_per_step': coverage_per_step,
        'coverage_perdim': float(perdim_coverage),
        'avg_width': float(avg_width),
        'rmse_overall': float(rmse_overall),
        'rmse_per_step': rmse_per_step,
        'predictions': predictions,
        'lower_bounds': lower,
        'upper_bounds': upper,
        'targets': targets,
        'n_rollouts': len(all_predictions),
        'use_assimilation': use_assimilation
    }


if __name__ == "__main__":
    """Quick test of EKF implementation."""
    print("Testing Extended Kalman Filter for Lorenz 63")
    print("=" * 60)
    
    from lorenz63 import generate_lorenz63_dataset
    
    params = Lorenz63Params(sigma=10.0, rho=28.0, beta=8/3)
    
    clean, noisy, _ = generate_lorenz63_dataset(
        Ninit=1, T=1000, dt=0.01,
        sigma_noise=1.0, burn_in=100,
        params=params, seed=42
    )
    
    series = noisy[0]
    
    ekf = ExtendedKalmanFilter(
        params=params,
        dt=0.01,
        process_noise_std=1e-4,
        observation_noise_std=1.0
    )
    
    print("\n1. Testing single forecast...")
    result = run_ekf_forecast(ekf, series, start_t=100, horizon=10, confidence=0.90)
    print(f"   Predictions shape: {result['predictions'].shape}")
    print(f"   First prediction: {result['predictions'][0]}")
    print(f"   First interval: [{result['lower_bounds'][0]}, {result['upper_bounds'][0]}]")
    
    print("\n2. Testing coverage evaluation...")
    start_indices = np.arange(100, 200, 10)
    eval_result = evaluate_ekf_coverage(ekf, series, start_indices, horizon=10)
    print(f"   Coverage (joint): {eval_result['coverage_overall']:.4f}")
    print(f"   Coverage (per-dim): {eval_result['coverage_perdim']:.4f}")
    print(f"   Average width: {eval_result['avg_width']:.4f}")
    print(f"   RMSE: {eval_result['rmse_overall']:.4f}")
    
    print("\n" + "=" * 60)
    print("EKF test completed successfully!")