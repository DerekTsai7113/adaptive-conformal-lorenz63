
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import List, Dict
import json
from pathlib import Path


@dataclass
class Lorenz63Config:
   
    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0
    

@dataclass
class IntegrationConfig:
    
    method: str = "RK4"
    dt: float = 0.01
    T: int = 10000  #  time steps per trajectory
    Ninit: int = 10  # trajectories
    burn_in: int = 1000  # Burn-in step
    

@dataclass
class NoiseConfig:
    sigma_noise_levels: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    

@dataclass
class DataSplitConfig:
    train_start: int = 0
    train_end: int = 6000
    cal_start: int = 6001
    cal_end: int = 8000
    test_start: int = 8001
    test_end: int = 10000
    
    @property
    def train_size(self):
        return self.train_end - self.train_start
    
    @property
    def cal_size(self):
        return self.cal_end - self.cal_start
    
    @property
    def test_size(self):
        return self.test_end - self.test_start


@dataclass
class LSTMConfig:

    input_dim: int = 3  # (x, y, z)
    hidden_size: int = 128
    num_layers: int = 2
    output_dim: int = 3
    window_size: int = 50  # k in paper
    
    # Training
    batch_size: int = 64
    learning_rate: float = 0.001
    num_epochs: int = 100
    optimizer: str = "Adam"
    loss_function: str = "MSE"
    
    # Regularization+Early Stopping
    dropout: float = 0.0
    weight_decay: float = 0.0
    early_stopping_patience: int = 15
    early_stopping_min_delta: float = 1e-6
    
    val_split: float = 0.1


@dataclass
class ForecastConfig:
    horizons: List[int] = field(default_factory=lambda: [10, 50, 100])
    modes: List[str] = field(default_factory=lambda: ["open-loop", "closed-loop"])


@dataclass
class ConformalConfig:
    alpha: float = 0.1  # Target coverage = 1 - alpha = 0.90
    
    # Rolling window 
    rolling_window_sizes: List[int] = field(default_factory=lambda: [50, 100, 200, 500])
    
    # EWMA parameters
    ewma_lambdas: List[float] = field(default_factory=lambda: [0.90, 0.95, 0.99])
    
    # Update frequency (update quantile every N steps to reduce computation)
    update_frequency: int = 5
    

@dataclass
class RegionConfig:
    x_range: List[float] = field(default_factory=lambda: [-20.0, 20.0])
    y_range: List[float] = field(default_factory=lambda: [-30.0, 30.0])
    grid_size: int = 10 


@dataclass
class ExperimentConfig:
    lorenz63: Lorenz63Config = field(default_factory=Lorenz63Config)
    integration: IntegrationConfig = field(default_factory=IntegrationConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    data_split: DataSplitConfig = field(default_factory=DataSplitConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    conformal: ConformalConfig = field(default_factory=ConformalConfig)
    region: RegionConfig = field(default_factory=RegionConfig)
    
    random_seed: int = 42
    
    data_dir: str = "./data"
    model_dir: str = "./models"
    results_dir: str = "./results"
    figures_dir: str = "./figures"
    logs_dir: str = "./logs"
    
    def __post_init__(self):
        for dir_attr in ['data_dir', 'model_dir', 'results_dir', 'figures_dir', 'logs_dir']:
            path = Path(getattr(self, dir_attr))
            path.mkdir(parents=True, exist_ok=True)
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    def save(self, filepath: str):
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"Configuration saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str):
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        config = cls(
            lorenz63=Lorenz63Config(**config_dict['lorenz63']),
            integration=IntegrationConfig(**config_dict['integration']),
            noise=NoiseConfig(**config_dict['noise']),
            data_split=DataSplitConfig(**config_dict['data_split']),
            lstm=LSTMConfig(**config_dict['lstm']),
            forecast=ForecastConfig(**config_dict['forecast']),
            conformal=ConformalConfig(**config_dict['conformal']),
            region=RegionConfig(**config_dict['region']),
            random_seed=config_dict['random_seed'],
            data_dir=config_dict['data_dir'],
            model_dir=config_dict['model_dir'],
            results_dir=config_dict['results_dir'],
            figures_dir=config_dict['figures_dir'],
            logs_dir=config_dict['logs_dir']
        )
        print(f"Configuration loaded from {filepath}")
        return config
    
    def __str__(self):
        lines = ["=" * 60, "Experiment Configuration", "=" * 60]
        for key, value in self.to_dict().items():
            if isinstance(value, dict):
                lines.append(f"\n{key}:")
                for k, v in value.items():
                    lines.append(f"  {k}: {v}")
            else:
                lines.append(f"{key}: {value}")
        lines.append("=" * 60)
        return "\n".join(lines)


def set_random_seeds(seed: int = 42):
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass 
    
    print(f"Random seeds set to {seed} for reproducibility")


if __name__ == "__main__":
    config = ExperimentConfig()
    print(config)
    
    config.save("config.json")
    
    loaded_config = ExperimentConfig.load("config.json")
    
    set_random_seeds(config.random_seed)