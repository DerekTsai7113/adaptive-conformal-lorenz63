
import torch
import torch.nn as nn
from typing import Tuple, Optional


class LSTMForecaster(nn.Module):

    
    def __init__(
        self,
        input_dim: int = 3,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_dim: int = 3,
        dropout: float = 0.0
    ):

        super(LSTMForecaster, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_dim = output_dim
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Fully connected output layer
        self.fc = nn.Linear(hidden_size, output_dim)
    
    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> torch.Tensor:

        # lstm_out shape:(batch, sequence_length, hidden_size)
        # hidden shape:(num_layers, batch, hidden_size)
        lstm_out, hidden = self.lstm(x, hidden)
        
        # Take the output from the last time step
        # last_output shape: (batch, hidden_size)
        last_output = lstm_out[:, -1, :]
        
        # Fully connected layer
        # output shape:(batch, output_dim)
        output = self.fc(last_output)
        
        return output
    
    def predict_one_step(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:

        lstm_out, hidden = self.lstm(x, hidden)
        last_output = lstm_out[:, -1, :]
        output = self.fc(last_output)
        return output, hidden
    
    def open_loop_forecast(
        self,
        history: torch.Tensor,
        true_future: torch.Tensor
    ) -> torch.Tensor:

        batch_size, horizon, _ = true_future.shape
        predictions = []
        
        # Start with initial
        current_window = history
        
        for h in range(horizon):
            # Predict next step
            pred = self.forward(current_window)
            predictions.append(pred)
            
            # Update window with TRUE observation
            if h < horizon - 1:
                next_obs = true_future[:, h, :].unsqueeze(1)  # (batch, 1, input_dim)
                current_window = torch.cat([current_window[:, 1:, :], next_obs], dim=1)
        
        # Stack predictions
        predictions = torch.stack(predictions, dim=1)  # (batch, horizon, output_dim)
        return predictions
    
    def closed_loop_forecast(
        self,
        history: torch.Tensor,
        horizon: int
    ) -> torch.Tensor:

        batch_size = history.shape[0]
        predictions = []
        
        # Start with initial history
        current_window = history
        
        for h in range(horizon):
            # Predict next step
            pred = self.forward(current_window)
            predictions.append(pred)
            
            # Update window with PREDICTED observation
            pred_unsqueezed = pred.unsqueeze(1)  # (batch, 1, output_dim)
            current_window = torch.cat([current_window[:, 1:, :], pred_unsqueezed], dim=1)
        
        # Stack predictions
        predictions = torch.stack(predictions, dim=1)  # (batch, horizon, output_dim)
        return predictions


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: nn.Module):
    print("=" * 60)
    print("Model Summary")
    print("=" * 60)
    print(f"Architecture: {model.__class__.__name__}")
    print(f"  Input dim: {model.input_dim}")
    print(f"  Hidden size: {model.hidden_size}")
    print(f"  Num layers: {model.num_layers}")
    print(f"  Output dim: {model.output_dim}")
    print(f"Total parameters: {count_parameters(model):,}")
    print("=" * 60)


if __name__ == "__main__":
    
    print("Testing LSTM Forecaster")
    print("=" * 60)
    
    # Create model
    model = LSTMForecaster(
        input_dim=3,
        hidden_size=128,
        num_layers=2,
        output_dim=3,
        dropout=0.1
    )
    
    model_summary(model)
    
    batch_size = 16
    window_size = 50
    horizon = 10
    
    print("\n1. Testing forward pass...")
    x = torch.randn(batch_size, window_size, 3)
    output = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {output.shape}")
    assert output.shape == (batch_size, 3), "Forward pass failed!"
    
    # open-loop
    print("\n2. Testing open-loop forecasting...")
    history = torch.randn(batch_size, window_size, 3)
    true_future = torch.randn(batch_size, horizon, 3)
    open_loop_preds = model.open_loop_forecast(history, true_future)
    print(f"   History shape: {history.shape}")
    print(f"   True future shape: {true_future.shape}")
    print(f"   Predictions shape: {open_loop_preds.shape}")
    assert open_loop_preds.shape == (batch_size, horizon, 3), "Open-loop forecasting failed!"
    
    # closed-loop
    print("\n3. Testing closed-loop forecasting...")
    closed_loop_preds = model.closed_loop_forecast(history, horizon)
    print(f"   History shape: {history.shape}")
    print(f"   Predictions shape: {closed_loop_preds.shape}")
    assert closed_loop_preds.shape == (batch_size, horizon, 3), "Closed-loop forecasting failed!"
    
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)