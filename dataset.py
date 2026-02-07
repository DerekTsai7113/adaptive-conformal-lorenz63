"""
Sliding window dataset creation
Data standardization
Train/calibration/test splitting
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional, List
from sklearn.preprocessing import StandardScaler
import pickle


class TimeSeriesScaler:
    def __init__(self):
        self.scaler = StandardScaler()
        self.fitted = False
    
    def fit(self, data: np.ndarray):
        # Flatten(in case of shape (Ninit, T, d))
        if len(data.shape) == 3:
            Ninit, T, d = data.shape
            data = data.reshape(-1, d)
        
        self.scaler.fit(data)
        self.fitted = True
        print(f"Scaler fitted on data with shape {data.shape}")
        print(f"  Mean: {self.scaler.mean_}")
        print(f"  Std: {np.sqrt(self.scaler.var_)}")
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Scaler must be fitted before transform")
        
        original_shape = data.shape
        
        # Flatten
        if len(data.shape) == 3:
            Ninit, T, d = data.shape
            data = data.reshape(-1, d)
        
        transformed = self.scaler.transform(data)
        
        # Reshape back to original
        if len(original_shape) == 3:
            transformed = transformed.reshape(original_shape)
        
        return transformed
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Scaler must be fitted before inverse_transform")
        
        original_shape = data.shape
        
        # Flatten if needed
        if len(data.shape) == 3:
            Ninit, T, d = data.shape
            data = data.reshape(-1, d)
        elif len(data.shape) == 2 and data.shape[0] == 1:
        
            pass
        
        inverse = self.scaler.inverse_transform(data)
        
        # Reshape
        if len(original_shape) == 3:
            inverse = inverse.reshape(original_shape)
        
        return inverse
    
    def save(self, filepath: str):
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"Scaler saved to {filepath}")
    
    def load(self, filepath: str):
        
        with open(filepath, 'rb') as f:
            self.scaler = pickle.load(f)
        self.fitted = True
        print(f"Scaler loaded from {filepath}")


def make_supervised_dataset(
    series: np.ndarray,
    window_size: int = 50,
    horizon: int = 1
) -> Tuple[np.ndarray, np.ndarray]:

    T, d = series.shape
    
    # Calculate number of valid windows
    N = T - window_size - horizon + 1
    
    if N <= 0:
        raise ValueError(f"Series too short: T={T}, need at least {window_size + horizon}")
    
    
    X = np.zeros((N, window_size, d))
    Y = np.zeros((N, d))
    
    for i in range(N):
        # Input window
        X[i] = series[i:i+window_size]
        # Target
        Y[i] = series[i+window_size+horizon-1]
    
    return X, Y


def split_trajectories(
    trajectories: np.ndarray,
    train_start: int,
    train_end: int,
    cal_start: int,
    cal_end: int,
    test_start: int,
    test_end: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    train_data = trajectories[:, train_start:train_end, :]
    cal_data = trajectories[:, cal_start:cal_end, :]
    test_data = trajectories[:, test_start:test_end, :]
    
    print(f"Data split:")
    print(f"  Train: {train_data.shape}")
    print(f"  Calibration: {cal_data.shape}")
    print(f"  Test: {test_data.shape}")
    
    return train_data, cal_data, test_data


def prepare_lstm_dataset(
    trajectories: np.ndarray,
    train_start: int,
    train_end: int,
    cal_start: int,
    cal_end: int,
    test_start: int,
    test_end: int,
    window_size: int = 50,
    normalize: bool = True,
    val_split: float = 0.1
) -> dict:

    print("=" * 60)
    print("Preparing LSTM Dataset")
    print("=" * 60)
    
    # Step 1:Split trajectories
    train_raw, cal_raw, test_raw = split_trajectories(
        trajectories, train_start, train_end, cal_start, cal_end, test_start, test_end
    )
    
    # Step 2:Fit scaler on training data
    scaler = None
    if normalize:
        print("\nNormalizing data...")
        scaler = TimeSeriesScaler()
        scaler.fit(train_raw)
        
        train_raw = scaler.transform(train_raw)
        cal_raw = scaler.transform(cal_raw)
        test_raw = scaler.transform(test_raw)
    
    # Step 3:Create supervised datasets for each trajectory,then concatenate
    print("\nCreating supervised datasets...")
    
    def create_supervised_from_multiple_trajs(trajs, window_size):
        X_list = []
        Y_list = []
        for i in range(trajs.shape[0]):
            X_i, Y_i = make_supervised_dataset(trajs[i], window_size, horizon=1)
            X_list.append(X_i)
            Y_list.append(Y_i)
        X = np.concatenate(X_list, axis=0)
        Y = np.concatenate(Y_list, axis=0)
        return X, Y
    
    X_train_full, Y_train_full = create_supervised_from_multiple_trajs(train_raw, window_size)
    X_cal, Y_cal = create_supervised_from_multiple_trajs(cal_raw, window_size)
    X_test, Y_test = create_supervised_from_multiple_trajs(test_raw, window_size)
    
    # Step 4:Split training into train/val
    n_train = len(X_train_full)
    n_val = int(n_train * val_split)
    n_train_final = n_train - n_val
    
    # Random shuffle for train/val split
    indices = np.random.permutation(n_train)
    train_indices = indices[:n_train_final]
    val_indices = indices[n_train_final:]
    
    X_train = X_train_full[train_indices]
    Y_train = Y_train_full[train_indices]
    X_val = X_train_full[val_indices]
    Y_val = Y_train_full[val_indices]
    
    print(f"\nFinal dataset sizes:")
    print(f"  Train: X={X_train.shape}, Y={Y_train.shape}")
    print(f"  Val:   X={X_val.shape}, Y={Y_val.shape}")
    print(f"  Cal:   X={X_cal.shape}, Y={Y_cal.shape}")
    print(f"  Test:  X={X_test.shape}, Y={Y_test.shape}")
    
    return {
        'X_train': X_train,
        'Y_train': Y_train,
        'X_val': X_val,
        'Y_val': Y_val,
        'X_cal': X_cal,
        'Y_cal': Y_cal,
        'X_test': X_test,
        'Y_test': Y_test,
        'scaler': scaler,
        'train_raw': train_raw,
        'cal_raw': cal_raw,
        'test_raw': test_raw
    }


class LorenzDataset(Dataset):

    
    def __init__(self, X: np.ndarray, Y: np.ndarray):

        self.X = torch.FloatTensor(X)
        self.Y = torch.FloatTensor(Y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


def save_dataset(dataset_dict: dict, filepath: str):
    # Convert scaler to dict for pickle
    save_dict = dataset_dict.copy()
    if 'scaler' in save_dict and save_dict['scaler'] is not None:
        # Scaler will be saved separately
        scaler = save_dict.pop('scaler')
        np.savez(filepath, **save_dict)
        scaler.save(filepath.replace('.npz', '_scaler.pkl'))
    else:
        np.savez(filepath, **save_dict)
    print(f"Dataset saved to {filepath}")


def load_dataset(filepath: str) -> dict:
    data = np.load(filepath)
    dataset_dict = {key: data[key] for key in data.files}
    
    # Load scaler if exists
    scaler_path = filepath.replace('.npz', '_scaler.pkl')
    try:
        scaler = TimeSeriesScaler()
        scaler.load(scaler_path)
        dataset_dict['scaler'] = scaler
    except FileNotFoundError:
        dataset_dict['scaler'] = None
    
    print(f"Dataset loaded from {filepath}")
    return dataset_dict


if __name__ == "__main__":
    
    print("=" * 60)
    print("Testing Dataset Preparation")
    print("=" * 60)
    
    Ninit, T, d = 5, 1000, 3
    fake_trajectories = np.random.randn(Ninit, T, d)
    
    print("\n1. Testing supervised dataset creation...")
    X, Y = make_supervised_dataset(fake_trajectories[0], window_size=50, horizon=1)
    print(f"   X shape: {X.shape}, Y shape: {Y.shape}")
    
    print("\n2. Testing full preparation pipeline...")
    dataset = prepare_lstm_dataset(
        fake_trajectories,
        train_start=0,
        train_end=600,
        cal_start=600,
        cal_end=800,
        test_start=800,
        test_end=1000,
        window_size=50,
        normalize=True,
        val_split=0.1
    )
    
    print("\n3. Testing PyTorch Dataset...")
    torch_dataset = LorenzDataset(dataset['X_train'], dataset['Y_train'])
    print(f"   Dataset length: {len(torch_dataset)}")
    x_sample, y_sample = torch_dataset[0]
    print(f"   Sample shapes: X={x_sample.shape}, Y={y_sample.shape}")
    
    print("\n4. Testing save/load...")
    save_dataset(dataset, "test_dataset.npz")
    loaded_dataset = load_dataset("test_dataset.npz")
    print(f"   Loaded keys: {loaded_dataset.keys()}")
    
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)