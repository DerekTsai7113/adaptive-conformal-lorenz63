
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional
import json
from pathlib import Path
import logging
from datetime import datetime


def setup_logger(log_dir: str, name: str = "experiment") -> logging.Logger:

    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    logger.handlers = []
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"{name}_{timestamp}.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)
    
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    logger.info(f"Logger initialized. Log file: {log_file}")
    return logger


def compute_rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
    return np.sqrt(np.mean((predictions - targets) ** 2))


def compute_mae(predictions: np.ndarray, targets: np.ndarray) -> float:
    return np.mean(np.abs(predictions - targets))


def compute_per_dimension_rmse(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((predictions - targets) ** 2, axis=0))


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Optional[str] = None,
    show: bool = True
):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    ax.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss (MSE)', fontsize=12)
    ax.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add best validation loss marker
    best_epoch = np.argmin(val_losses) + 1
    best_loss = min(val_losses)
    ax.scatter([best_epoch], [best_loss], color='red', s=100, zorder=5, marker='*')
    ax.annotate(f'Best: {best_loss:.6f}',
                xy=(best_epoch, best_loss),
                xytext=(10, 10), textcoords='offset points',
                fontsize=10, color='red',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_predictions_vs_truth(
    predictions: np.ndarray,
    truth: np.ndarray,
    title: str = "Predictions vs Ground Truth",
    save_path: Optional[str] = None,
    show: bool = True,
    max_points: int = 500
):
    T, d = predictions.shape
    
    #Subsample if too many points
    if T > max_points:
        indices = np.linspace(0, T-1, max_points, dtype=int)
        predictions = predictions[indices]
        truth = truth[indices]
        T = max_points
    
    time = np.arange(T)
    dim_names = ['X', 'Y', 'Z'] if d == 3 else [f'Dim {i}' for i in range(d)]
    
    fig, axes = plt.subplots(d, 1, figsize=(12, 3*d))
    if d == 1:
        axes = [axes]
    
    for i, ax in enumerate(axes):
        ax.plot(time, truth[:, i], 'b-', label='Ground Truth', linewidth=1.5, alpha=0.7)
        ax.plot(time, predictions[:, i], 'r--', label='Prediction', linewidth=1.5, alpha=0.7)
        
        ax.set_xlabel('Time Step')
        ax.set_ylabel(dim_names[i])
        ax.set_title(f'{dim_names[i]} - RMSE: {compute_rmse(predictions[:, i:i+1], truth[:, i:i+1]):.4f}')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Predictions plot saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_forecast_comparison(
    history: np.ndarray,
    truth: np.ndarray,
    open_loop_preds: np.ndarray,
    closed_loop_preds: np.ndarray,
    title: str = "Open-loop vs Closed-loop Forecasting",
    save_path: Optional[str] = None,
    show: bool = True
):
    window_size, d = history.shape
    horizon, _ = truth.shape
    
    time_hist = np.arange(-window_size, 0)
    time_future = np.arange(0, horizon)
    
    dim_names = ['X', 'Y', 'Z'] if d == 3 else [f'Dim {i}' for i in range(d)]
    
    fig, axes = plt.subplots(d, 1, figsize=(12, 3*d))
    if d == 1:
        axes = [axes]
    
    for i, ax in enumerate(axes):
        # Plot history
        ax.plot(time_hist, history[:, i], 'k-', label='History', linewidth=2)
        
        # Plot truth
        ax.plot(time_future, truth[:, i], 'b-', label='Ground Truth', linewidth=2, alpha=0.7)
        
        # Plot predictions
        ax.plot(time_future, open_loop_preds[:, i], 'g--', 
                label=f'Open-loop (RMSE: {compute_rmse(open_loop_preds[:, i:i+1], truth[:, i:i+1]):.3f})',
                linewidth=2, alpha=0.7)
        ax.plot(time_future, closed_loop_preds[:, i], 'r--', 
                label=f'Closed-loop (RMSE: {compute_rmse(closed_loop_preds[:, i:i+1], truth[:, i:i+1]):.3f})',
                linewidth=2, alpha=0.7)
        
        ax.axvline(x=0, color='gray', linestyle=':', linewidth=2, alpha=0.5)
        
        ax.set_xlabel('Time Step')
        ax.set_ylabel(dim_names[i])
        ax.set_title(f'{dim_names[i]} Component')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Forecast comparison plot saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def save_metrics(metrics: Dict, filepath: str):

    # Convert numpy types to Python types
    def convert_to_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    serializable_metrics = {k: convert_to_serializable(v) for k, v in metrics.items()}
    
    with open(filepath, 'w') as f:
        json.dump(serializable_metrics, f, indent=2)
    
    print(f"Metrics saved to {filepath}")


def load_metrics(filepath: str) -> Dict:
    with open(filepath, 'r') as f:
        metrics = json.load(f)
    
    print(f"Metrics loaded from {filepath}")
    return metrics


class EarlyStopping:
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0, verbose: bool = True):

        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_epoch = 0
    
    def __call__(self, epoch: int, val_loss: float) -> bool:

        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_epoch = epoch
        elif val_loss < self.best_loss - self.min_delta:
            # Improvement
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            if self.verbose:
                print(f"  [EarlyStopping] Validation loss improved to {val_loss:.6f}")
        else:
            # No improvement
            self.counter += 1
            if self.verbose:
                print(f"  [EarlyStopping] No improvement for {self.counter}/{self.patience} epochs")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"  [EarlyStopping] Stopping training at epoch {epoch}")
                    print(f"  [EarlyStopping] Best validation loss: {self.best_loss:.6f} at epoch {self.best_epoch}")
        
        return self.early_stop


if __name__ == "__main__":
    
    print("Testing utility functions")
    print("=" * 60)
    
    print("\n1. Testing logger...")
    logger = setup_logger("./logs", "test")
    logger.info("Test log message")
    
    print("\n2. Testing metrics...")
    pred = np.random.randn(100, 3)
    truth = np.random.randn(100, 3)
    rmse = compute_rmse(pred, truth)
    mae = compute_mae(pred, truth)
    print(f"   RMSE: {rmse:.4f}")
    print(f"   MAE: {mae:.4f}")
    
    print("\n3. Testing plotting...")
    train_losses = [1.0, 0.8, 0.6, 0.5, 0.45, 0.43, 0.42, 0.41, 0.40, 0.40]
    val_losses = [1.1, 0.9, 0.65, 0.52, 0.48, 0.46, 0.45, 0.45, 0.46, 0.47]
    plot_training_curves(train_losses, val_losses, 
                        save_path="./figures/test_training_curves.png",
                        show=False)
    
    print("\n4. Testing early stopping...")
    early_stopping = EarlyStopping(patience=3, min_delta=0.01)
    val_losses = [1.0, 0.9, 0.85, 0.84, 0.84, 0.84, 0.85]
    for epoch, loss in enumerate(val_losses):
        should_stop = early_stopping(epoch, loss)
        if should_stop:
            print(f"   Training would stop at epoch {epoch}")
            break
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)