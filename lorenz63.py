
import numpy as np
from typing import Tuple, List, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

"""Parameters for the Lorenz 63 system"""
@dataclass
class Lorenz63Params:
    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0


def lorenz63_vector_field(state: np.ndarray, params: Lorenz63Params) -> np.ndarray:

    x, y, z = state
    
    dx = params.sigma * (y - x)
    dy = x * (params.rho - z) - y
    dz = x * y - params.beta * z
    
    return np.array([dx, dy, dz])


def rk4_step(f, state: np.ndarray, dt: float, params: Lorenz63Params) -> np.ndarray:

    k1 = f(state, params)
    k2 = f(state + 0.5 * dt * k1, params)
    k3 = f(state + 0.5 * dt * k2, params)
    k4 = f(state + dt * k3, params)
    
    return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


def rk4_integrate(
    f,
    x0: np.ndarray,
    dt: float,
    steps: int,
    params: Lorenz63Params
) -> np.ndarray:

    trajectory = np.zeros((steps + 1, 3))
    trajectory[0] = x0
    
    state = x0.copy()
    for i in range(steps):
        state = rk4_step(f, state, dt, params)
        trajectory[i + 1] = state
    
    return trajectory


def sample_initial_conditions_on_attractor(
    Ninit: int,
    burn_in: int = 1000,
    dt: float = 0.01,
    params: Optional[Lorenz63Params] = None,
    seed: Optional[int] = None
) -> np.ndarray:

    if params is None:
        params = Lorenz63Params()
    
    if seed is not None:
        np.random.seed(seed)
    
    # Start from a random point near the attractor
    # Classic attractor ranges: x ∈ [-20, 20], y ∈ [-30, 30], z ∈ [0, 50]
    x0 = np.array([
        np.random.uniform(-15, 15),
        np.random.uniform(-20, 20),
        np.random.uniform(10, 40)
    ])
    
    spacing = max(1, burn_in // Ninit)
    total_steps = burn_in + (Ninit - 1) * spacing
    
    trajectory = rk4_integrate(
        lorenz63_vector_field,
        x0,
        dt,
        total_steps,
        params
    )
    
    # Sample Ninit points starting after burn_in
    initial_conditions = np.zeros((Ninit, 3))
    for i in range(Ninit):
        idx = burn_in + i * spacing
        initial_conditions[i] = trajectory[idx]
    
    return initial_conditions


def add_measurement_noise(
    trajectory: np.ndarray,
    sigma_noise: float,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Add i.i.d. Gaussian measurement noise to a clean trajectory.
    
    Noise model: x̃_t = x_t + ε_t, where ε_t ~ N(0, σ²I₃)
    
    """
    if seed is not None:
        np.random.seed(seed)
    
    T, d = trajectory.shape
    noise = np.random.normal(0, sigma_noise, size=(T, d))
    noisy_trajectory = trajectory + noise
    
    return noisy_trajectory


def generate_lorenz63_dataset(
    Ninit: int = 10,
    T: int = 10000,
    dt: float = 0.01,
    sigma_noise: float = 1.0,
    burn_in: int = 1000,
    params: Optional[Lorenz63Params] = None,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    if params is None:
        params = Lorenz63Params()
    
    if seed is not None:
        np.random.seed(seed)
    
    print(f"Generating {Ninit} Lorenz 63 trajectories...")
    print(f"  T={T}, dt={dt}, σ_noise={sigma_noise}")
    print(f"  Parameters: σ={params.sigma}, ρ={params.rho}, β={params.beta:.4f}")
    
    # Sample initial conditions on the attractor
    initial_conditions = sample_initial_conditions_on_attractor(
        Ninit, burn_in, dt, params, seed
    )
    
    # Generate clean trajectories
    clean_trajectories = np.zeros((Ninit, T, 3))
    noisy_trajectories = np.zeros((Ninit, T, 3))
    
    for i in range(Ninit):
        if (i + 1) % 5 == 0 or i == 0:
            print(f"  Generating trajectory {i+1}/{Ninit}...")
        
        # Integrate
        clean_traj = rk4_integrate(
            lorenz63_vector_field,
            initial_conditions[i],
            dt,
            T - 1,  # T-1 steps to get T points (including initial)
            params
        )
        
        clean_trajectories[i] = clean_traj
        
        # Add noise
        noisy_traj = add_measurement_noise(
            clean_traj,
            sigma_noise,
            seed=seed + i if seed is not None else None
        )
        noisy_trajectories[i] = noisy_traj
    
    print("Dataset generation complete!")
    return initial_conditions, clean_trajectories, noisy_trajectories


def plot_lorenz_attractor(
    trajectory: np.ndarray,
    title: str = "Lorenz 63 Attractor",
    save_path: Optional[str] = None,
    show: bool = True
):

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2],
            linewidth=0.5, alpha=0.7)
    
    ax.scatter(trajectory[0, 0], trajectory[0, 1], trajectory[0, 2],
              c='green', marker='o', s=100, label='Start')
    ax.scatter(trajectory[-1, 0], trajectory[-1, 1], trajectory[-1, 2],
              c='red', marker='x', s=100, label='End')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def compute_trajectory_statistics(trajectories: np.ndarray) -> dict:

    stats = {
        'mean': np.mean(trajectories, axis=(0, 1)),
        'std': np.std(trajectories, axis=(0, 1)),
        'min': np.min(trajectories, axis=(0, 1)),
        'max': np.max(trajectories, axis=(0, 1)),
        'x_range': [np.min(trajectories[:, :, 0]), np.max(trajectories[:, :, 0])],
        'y_range': [np.min(trajectories[:, :, 1]), np.max(trajectories[:, :, 1])],
        'z_range': [np.min(trajectories[:, :, 2]), np.max(trajectories[:, :, 2])]
    }
    return stats


if __name__ == "__main__":

    print("=" * 60)
    print("Testing Lorenz 63 System")
    print("=" * 60)
    
    params = Lorenz63Params()
    x0 = np.array([1.0, 1.0, 1.0])
    dt = 0.01
    steps = 10000
    
    print(f"\nIntegrating from x0={x0} for {steps} steps...")
    trajectory = rk4_integrate(lorenz63_vector_field, x0, dt, steps, params)
    
    print(f"Trajectory shape: {trajectory.shape}")
    print(f"Final state: {trajectory[-1]}")
    
    # Generate full dataset
    print("\n" + "=" * 60)
    print("Generating full dataset")
    print("=" * 60)
    
    initial_conditions, clean_trajs, noisy_trajs = generate_lorenz63_dataset(
        Ninit=3,
        T=1000,
        dt=0.01,
        sigma_noise=1.0,
        seed=42
    )
    
    print(f"\nDataset shapes:")
    print(f"  Initial conditions: {initial_conditions.shape}")
    print(f"  Clean trajectories: {clean_trajs.shape}")
    print(f"  Noisy trajectories: {noisy_trajs.shape}")
    
    # Compute statistics
    stats = compute_trajectory_statistics(clean_trajs)
    print(f"\nTrajectory statistics:")
    print(f"  X range: [{stats['x_range'][0]:.2f}, {stats['x_range'][1]:.2f}]")
    print(f"  Y range: [{stats['y_range'][0]:.2f}, {stats['y_range'][1]:.2f}]")
    print(f"  Z range: [{stats['z_range'][0]:.2f}, {stats['z_range'][1]:.2f}]")
    
    # Plot first trajectory
    print("\nPlotting attractor...")
    plot_lorenz_attractor(
        clean_trajs[0],
        title="Lorenz 63 Attractor (Clean)",
        save_path="lorenz63_test.png"
    )