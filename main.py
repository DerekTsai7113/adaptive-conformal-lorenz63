"""
Setup and configuration
Data generation (Lorenz 63 + RK4 + noise)
Dataset preparation (sliding windows + normalization)
LSTM training

"""

import argparse
import numpy as np
import torch
from pathlib import Path
import sys

from config import ExperimentConfig, set_random_seeds
from lorenz63 import (
    generate_lorenz63_dataset,
    Lorenz63Params,
    plot_lorenz_attractor,
    compute_trajectory_statistics
)
from dataset import (
    prepare_lstm_dataset,
    save_dataset,
    load_dataset
)
from train import train_lstm_model
from utils import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(
        description="Lorenz 63 LSTM Forecasting Experiment"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config JSON file (if None, uses default config)"
    )
    parser.add_argument(
        "--load-data",
        type=str,
        default=None,
        help="Path to load existing dataset (skips data generation)"
    )
    parser.add_argument(
        "--load-model",
        type=str,
        default=None,
        help="Path to load pretrained model (skips training)"
    )
    parser.add_argument(
        "--sigma-noise",
        type=float,
        default=None,
        help="Override noise level (default: 1.0)"
    )
    parser.add_argument(
        "--skip-vis",
        action="store_true",
        help="Skip visualization steps for faster execution"
    )
    
    return parser.parse_args()


def main():
    
    # Parse arguments
    args = parse_args()
    
    print("=" * 80)
    print("ADAPTIVE CONFORMAL PREDICTION FOR CHAOTIC TIME SERIES")
    print("Lorenz 63 System with LSTM Forecasting")
    print("=" * 80)

    print("\n" + "=" * 80)
    print("STEP 0: SETUP AND CONFIGURATION")
    print("=" * 80)
    
    # Load or create configuration
    if args.config:
        print(f"Loading configuration from {args.config}...")
        config = ExperimentConfig.load(args.config)
    else:
        print("Using default configuration...")
        config = ExperimentConfig()
    
    if args.sigma_noise is not None:
        print(f"Overriding noise level to {args.sigma_noise}")
        config.noise.sigma_noise_levels = [args.sigma_noise]
    
    config_path = Path(config.results_dir) / "experiment_config.json"
    config.save(str(config_path))
    
    set_random_seeds(config.random_seed)
    
    logger = setup_logger(config.logs_dir, "main_experiment")
    logger.info("Configuration loaded and saved")
    logger.info(f"Random seed: {config.random_seed}")
    
    sigma_noise = config.noise.sigma_noise_levels[0]
    logger.info(f"Using noise level: σ_noise = {sigma_noise}")
    

    print("\n" + "=" * 80)
    print("STEP 1: DATA GENERATION")
    print("=" * 80)
    
    if args.load_data:
        print(f"Loading existing dataset from {args.load_data}...")
        dataset_dict = load_dataset(args.load_data)
        logger.warning("Loading from saved dataset - raw trajectories may not be available")
    else:
        #Lorenz 63 parameters
        lorenz_params = Lorenz63Params(
            sigma=config.lorenz63.sigma,
            rho=config.lorenz63.rho,
            beta=config.lorenz63.beta
        )
        
        logger.info("Generating Lorenz 63 trajectories...")
        logger.info(f"  Number of trajectories: {config.integration.Ninit}")
        logger.info(f"  Time steps per trajectory: {config.integration.T}")
        logger.info(f"  Integration dt: {config.integration.dt}")
        logger.info(f"  Noise level: {sigma_noise}")
        
        # Generate data
        initial_conditions, clean_trajectories, noisy_trajectories = generate_lorenz63_dataset(
            Ninit=config.integration.Ninit,
            T=config.integration.T,
            dt=config.integration.dt,
            sigma_noise=sigma_noise,
            burn_in=config.integration.burn_in,
            params=lorenz_params,
            seed=config.random_seed
        )
        
        # Compute and log statistics
        logger.info("\nTrajectory statistics:")
        stats = compute_trajectory_statistics(clean_trajectories)
        logger.info(f"  X range: [{stats['x_range'][0]:.2f}, {stats['x_range'][1]:.2f}]")
        logger.info(f"  Y range: [{stats['y_range'][0]:.2f}, {stats['y_range'][1]:.2f}]")
        logger.info(f"  Z range: [{stats['z_range'][0]:.2f}, {stats['z_range'][1]:.2f}]")
        
        # Visualize first trajectory
        if not args.skip_vis:
            logger.info("\nVisualizing Lorenz attractor...")
            attractor_path = Path(config.figures_dir) / "lorenz63_attractor.png"
            plot_lorenz_attractor(
                clean_trajectories[0],
                title=f"Lorenz 63 Attractor (σ={lorenz_params.sigma}, ρ={lorenz_params.rho}, β={lorenz_params.beta:.4f})",
                save_path=str(attractor_path),
                show=False
            )
        
        # Save raw data
        raw_data_path = Path(config.data_dir) / f"raw_trajectories_noise{sigma_noise}.npz"
        np.savez(
            raw_data_path,
            initial_conditions=initial_conditions,
            clean_trajectories=clean_trajectories,
            noisy_trajectories=noisy_trajectories
        )
        logger.info(f"\nRaw data saved to {raw_data_path}")
        

        print("\n" + "=" * 80)
        print("STEP 2: DATASET PREPARATION")
        print("=" * 80)
        
        logger.info("Preparing supervised learning dataset...")
        logger.info(f"  Window size: {config.lstm.window_size}")
        logger.info(f"  Train: [{config.data_split.train_start}, {config.data_split.train_end})")
        logger.info(f"  Calibration: [{config.data_split.cal_start}, {config.data_split.cal_end})")
        logger.info(f"  Test: [{config.data_split.test_start}, {config.data_split.test_end})")
        
        dataset_dict = prepare_lstm_dataset(
            trajectories=noisy_trajectories,
            train_start=config.data_split.train_start,
            train_end=config.data_split.train_end,
            cal_start=config.data_split.cal_start,
            cal_end=config.data_split.cal_end,
            test_start=config.data_split.test_start,
            test_end=config.data_split.test_end,
            window_size=config.lstm.window_size,
            normalize=True,
            val_split=config.lstm.val_split
        )
        
        dataset_path = Path(config.data_dir) / f"lstm_dataset_noise{sigma_noise}.npz"
        save_dataset(dataset_dict, str(dataset_path))
        logger.info(f"\nPrepared dataset saved to {dataset_path}")
    
    print("\n" + "=" * 80)
    print("STEP 3: LSTM TRAINING")
    print("=" * 80)
    
    if args.load_model:
        print(f"Loading pretrained model from {args.load_model}...")
        logger.info("Model loading not yet implemented for this script")
    else:
        logger.info("Starting LSTM training...")
        logger.info(f"  Architecture: {config.lstm.num_layers} layers, {config.lstm.hidden_size} hidden units")
        logger.info(f"  Batch size: {config.lstm.batch_size}")
        logger.info(f"  Learning rate: {config.lstm.learning_rate}")
        logger.info(f"  Max epochs: {config.lstm.num_epochs}")
        logger.info(f"  Early stopping patience: {config.lstm.early_stopping_patience}")
        
        model, history = train_lstm_model(
            dataset_dict=dataset_dict,
            config=config,
            device=None 
        )
        
        logger.info("\nTraining completed!")
        logger.info(f"  Best validation loss: {history['best_val_loss']:.6f}")
        logger.info(f"  Best epoch: {history['best_epoch']}")
        logger.info(f"  Total training time: {history['total_time']:.2f}s")
    

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print(f"\nResults saved to: {config.results_dir}")
    print(f"Models saved to: {config.model_dir}")
    print(f"Figures saved to: {config.figures_dir}")
    print(f"Logs saved to: {config.logs_dir}")
    print(f"Data saved to: {config.data_dir}")
    
    
    logger.info("\n" + "=" * 80)
    logger.info("EXPERIMENT COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)
    
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"\n{'='*80}")
        print("ERROR: Experiment failed!")
        print(f"{'='*80}")
        print(f"\n{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)