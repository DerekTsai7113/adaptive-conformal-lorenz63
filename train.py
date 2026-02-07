
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional
import time

from model import LSTMForecaster, model_summary
from dataset import LorenzDataset
from utils import (
    setup_logger, 
    compute_rmse, 
    compute_mae,
    plot_training_curves,
    plot_predictions_vs_truth,
    save_metrics,
    EarlyStopping
)


class LSTMTrainer:
    def __init__(
        self,
        model: LSTMForecaster,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0,
        early_stopping_patience: int = 15,
        early_stopping_min_delta: float = 1e-6,
        checkpoint_dir: str = "./models",
        log_dir: str = "./logs",
        logger_name: str = "lstm_training"
    ):

        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Optimizer
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            min_delta=early_stopping_min_delta,
            verbose=True
        )
        
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.logger = setup_logger(log_dir, logger_name)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_epoch = 0
    
    def train_epoch(self) -> float:

        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (X, Y) in enumerate(self.train_loader):
            X, Y = X.to(self.device), Y.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(X)
            loss = self.criterion(predictions, Y)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        num_batches = 0
        
        with torch.no_grad():
            for X, Y in self.val_loader:
                X, Y = X.to(self.device), Y.to(self.device)
                
                # Forward pass
                predictions = self.model(X)
                loss = self.criterion(predictions, Y)
                
                total_loss += loss.item()
                num_batches += 1
                
                # Store for RMSE calculation
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(Y.cpu().numpy())
        
        avg_loss = total_loss / num_batches
        
        # Compute RMSE
        all_predictions = np.concatenate(all_predictions, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        rmse = compute_rmse(all_predictions, all_targets)
        
        return avg_loss, rmse
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'best_epoch': self.best_epoch
        }

        latest_path = self.checkpoint_dir / "latest_checkpoint.pth"
        torch.save(checkpoint, latest_path)
        
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            self.logger.info(f"  Saved best model to {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str):

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_epoch = checkpoint['best_epoch']
        
        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")
        self.logger.info(f"  Best validation loss: {self.best_val_loss:.6f} at epoch {self.best_epoch}")
    
    def train(self, num_epochs: int, save_freq: int = 5) -> Dict:

        self.logger.info("=" * 60)
        self.logger.info("Starting Training")
        self.logger.info("=" * 60)
        
        model_summary(self.model)
        
        self.logger.info(f"\nTraining configuration:")
        self.logger.info(f"  Device: {self.device}")
        self.logger.info(f"  Number of epochs: {num_epochs}")
        self.logger.info(f"  Learning rate: {self.optimizer.param_groups[0]['lr']}")
        self.logger.info(f"  Batch size: {self.train_loader.batch_size}")
        self.logger.info(f"  Training samples: {len(self.train_loader.dataset)}")
        self.logger.info(f"  Validation samples: {len(self.val_loader.dataset)}")
        
        start_time = time.time()
        
        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()
            
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            val_loss, val_rmse = self.validate()
            self.val_losses.append(val_loss)
            
            self.scheduler.step(val_loss)
            
            epoch_time = time.time() - epoch_start

            self.logger.info(
                f"Epoch {epoch:3d}/{num_epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f} | "
                f"Val RMSE: {val_rmse:.6f} | "
                f"Time: {epoch_time:.2f}s"
            )
            
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
            
            if epoch % save_freq == 0 or is_best:
                self.save_checkpoint(epoch, is_best)

            if self.early_stopping(epoch, val_loss):
                self.logger.info("\nEarly stopping triggered!")
                break
        
        total_time = time.time() - start_time
        
        self.logger.info("\n" + "=" * 60)
        self.logger.info("Training Complete!")
        self.logger.info("=" * 60)
        self.logger.info(f"Total time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
        self.logger.info(f"Best validation loss: {self.best_val_loss:.6f} at epoch {self.best_epoch}")
        
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'best_epoch': self.best_epoch,
            'total_time': total_time
        }
        
        return history


def train_lstm_model(
    dataset_dict: Dict,
    config,
    device: Optional[torch.device] = None
) -> Tuple[LSTMForecaster, Dict]:

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_dataset = LorenzDataset(dataset_dict['X_train'], dataset_dict['Y_train'])
    val_dataset = LorenzDataset(dataset_dict['X_val'], dataset_dict['Y_val'])
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.lstm.batch_size,
        shuffle=True,
        num_workers=0 
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.lstm.batch_size,
        shuffle=False,
        num_workers=0
    )
    
    model = LSTMForecaster(
        input_dim=config.lstm.input_dim,
        hidden_size=config.lstm.hidden_size,
        num_layers=config.lstm.num_layers,
        output_dim=config.lstm.output_dim,
        dropout=config.lstm.dropout
    )
    
    trainer = LSTMTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=config.lstm.learning_rate,
        weight_decay=config.lstm.weight_decay,
        early_stopping_patience=config.lstm.early_stopping_patience,
        early_stopping_min_delta=config.lstm.early_stopping_min_delta,
        checkpoint_dir=config.model_dir,
        log_dir=config.logs_dir
    )
    
    history = trainer.train(num_epochs=config.lstm.num_epochs)
    
    best_model_path = Path(config.model_dir) / "best_model.pth"
    trainer.load_checkpoint(str(best_model_path))
    
    figures_dir = Path(config.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_training_curves(
        history['train_losses'],
        history['val_losses'],
        save_path=str(figures_dir / "training_curves.png"),
        show=False
    )
    
    save_metrics(history, str(Path(config.results_dir) / "training_history.json"))
    
    return trainer.model, history


if __name__ == "__main__":
    """Example training script"""
    
    print("=" * 60)
    print("LSTM Training Example")
    print("=" * 60)

    print("\nCreating dummy data for testing...")
    batch_size = 16
    window_size = 50
    n_samples = 1000
    
    X_train = np.random.randn(n_samples, window_size, 3)
    Y_train = np.random.randn(n_samples, 3)
    X_val = np.random.randn(200, window_size, 3)
    Y_val = np.random.randn(200, 3)
    
    train_dataset = LorenzDataset(X_train, Y_train)
    val_dataset = LorenzDataset(X_val, Y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print("\nCreating model...")
    model = LSTMForecaster(
        input_dim=3,
        hidden_size=64,  
        num_layers=2,
        output_dim=3,
        dropout=0.0
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = LSTMTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=0.001
    )
    
    print("\nTraining for 5 epochs...")
    history = trainer.train(num_epochs=5)
    
    print("\n" + "=" * 60)
    print("Training test completed!")
    print("=" * 60)