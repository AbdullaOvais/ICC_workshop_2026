#!/usr/bin/env python3
"""
Training script for Custom CSDI with LoRA Fine-tuning
=====================================================

This script provides an easy-to-use interface for training the Custom CSDI model
with LoRA adapters for different missing value ranges.

Usage:
    python train_custom_csdi.py --data_path dataset/normal_3cu4_4du4.csv
    python train_custom_csdi.py --data_path dataset/normal_3cu4_4du4.csv --quick_train
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
from datetime import datetime

# Add the current directory and CSDI directory to the path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CSDI'))

from models.CUSTOM_CSDI import LoRACSDIDataset, CustomCSSDITrainer, LoRACSDI, load_config


def determine_imputation_threshold(trainer, dataset, config, device, checkpoint_dir, n_samples=100):
    """
    Determine the optimal imputation threshold using validation data
    
    Args:
        trainer: CustomCSSDITrainer instance
        dataset: Training dataset
        config: Configuration dictionary
        device: Torch device
        checkpoint_dir: Directory with trained models
        n_samples: Number of validation samples to use
    
    Returns:
        float: Optimal threshold value
    """
    print("\n" + "="*50)
    print("DETERMINING IMPUTATION THRESHOLD")
    print("="*50)
    
    # Load the trained model
    base_model_path = os.path.join(checkpoint_dir, "base_model.pth")
    csdi_model = LoRACSDI(
        config=config,
        device=device,
        lora_r=config['lora']['r'],
        lora_alpha=config['lora']['alpha']
    )
    csdi_model.load_state_dict(torch.load(base_model_path, map_location=device))
    csdi_model.to(device)
    csdi_model.eval()
    
    # Sample validation sequences
    val_indices = torch.randperm(len(dataset))[:min(n_samples, len(dataset))]
    val_sequences = []
    
    for idx in val_indices:
        sample = dataset[idx]
        # Convert to numpy for easier manipulation
        seq = sample['observed_data'].numpy()  # (seq_len, n_features)
        val_sequences.append(seq)
    
    print(f"Using {len(val_sequences)} validation sequences for threshold determination")
    
    # Simulate anomalies by adding noise and masking
    imputation_errors = []
    
    for seq in val_sequences:
        # Create artificial anomaly by adding noise
        noise_level = 0.1  # 10% noise
        noisy_seq = seq + np.random.normal(0, noise_level * np.std(seq, axis=0), seq.shape)
        
        # Create mask for "anomalous" values (simulate MC dropout detection)
        # Randomly mask some values
        mask = np.random.random(seq.shape) > 0.3  # 30% missing
        
        # Apply mask to create observed data
        observed_data = torch.tensor(noisy_seq * mask, dtype=torch.float32).unsqueeze(0).to(device)
        cond_mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).to(device)
        
        # Get side info
        side_info = csdi_model.get_side_info(
            torch.arange(config['data']['seq_length']).float().to(device),
            cond_mask.permute(0, 2, 1)
        )
        
        # Select appropriate LoRA adapter (use middle range as default)
        missing_ratio = np.mean(~mask)
        lora_adapter = select_lora_adapter(missing_ratio, config)
        lora_path = os.path.join(checkpoint_dir, lora_adapter)
        
        if os.path.exists(lora_path):
            csdi_model.load_lora_weights(lora_path)
        
        # Impute
        imputed_samples = csdi_model.base_model.impute(
            observed_data.permute(0, 2, 1),
            cond_mask.permute(0, 2, 1),
            side_info,
            n_samples=1
        )
        
        imputed_seq = imputed_samples[0, 0].permute(1, 0).cpu().numpy()
        
        # Calculate imputation error (difference between imputed and original)
        error = np.max(np.abs(imputed_seq - seq))
        imputation_errors.append(error)
    
    imputation_errors = np.array(imputation_errors)
    
    # Determine threshold as a percentile of the imputation errors
    # Use 95th percentile to be conservative (most imputations should be within this)
    threshold = np.percentile(imputation_errors, 95)
    
    print(".4f")
    print(".4f")
    print(".4f")
    
    return threshold


def select_lora_adapter(missing_ratio, config):
    """Select the appropriate LoRA adapter based on missing ratio"""
    ranges = [tuple(r) for r in config['missing_ranges']]
    
    for min_ratio, max_ratio in ranges:
        if min_ratio <= missing_ratio <= max_ratio:
            return f"lora_{min_ratio}_{max_ratio}.pth"
    
    # Default to middle range
    return "lora_0.4_0.5.pth"


def load_custom_config(config_path: str = "custom_csdi_config.yaml") -> dict:
    """Load the custom CSDI configuration"""
    if not os.path.exists(config_path):
        config_path = os.path.join(os.path.dirname(__file__), "custom_csdi_config.yaml")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Merge with base CSDI config
    base_config = load_config()
    
    # Update base config with custom settings
    if 'train' in config:
        base_config['train'].update(config['train'])
    if 'diffusion' in config:
        base_config['diffusion'].update(config['diffusion'])
    if 'model' in config:
        base_config['model'].update(config['model'])
    
    # Add custom parameters
    base_config.update({k: v for k, v in config.items() 
                       if k not in ['train', 'diffusion', 'model']})
    
    return base_config


def setup_directories(config: dict):
    """Create necessary directories"""
    directories = [
        config['paths']['base_model_dir'],
        # config['paths']['lora_adapters_dir'],
        config['paths']['results_dir'],
        config['paths']['logs_dir']
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")


def main():
    parser = argparse.ArgumentParser(description='Train Custom CSDI with LoRA Fine-tuning')
    parser.add_argument('--data_path', type=str, required=False, default='dataset/normal_3cu4_4du4.csv',
                       help='Path to the training data CSV file')
    parser.add_argument('--config_path', type=str, default='custom_csdi_config.yaml',
                       help='Path to the custom configuration file')
    parser.add_argument('--quick_train', action='store_true',
                       help='Use reduced epochs for quick testing')
    parser.add_argument('--gpu_id', type=int, default=0,
                       help='GPU ID to use (default: 0)')
    parser.add_argument('--only_base', action='store_true',
                       help='Train only the base model, skip LoRA fine-tuning')
    parser.add_argument('--no_pairwise', action='store_true',
                       help='Disable pairwise topology transformation (use original data format)')
    parser.add_argument('--pair_aware_eval', action='store_true',
                       help='Enable pair-aware evaluation and anomaly detection')
    
    args = parser.parse_args()
    
    # Validate data path
    if not os.path.exists(args.data_path):
        print(f"Error: Data file not found: {args.data_path}")
        return
    
    # Set device
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu_id}')
        print(f"Using GPU: {device}")
    else:
        device = torch.device('cpu')
        print("CUDA not available, using CPU")
    
    # Load configuration
    print("Loading configuration...")
    config = load_custom_config(args.config_path)
    
    # Adjust for quick training if requested
    if args.quick_train:
        print("Quick training mode enabled")
        config['train']['epochs'] = 2
        config['lora']['epochs'] = 2
        config['train']['itr_per_epoch'] = 5
    
    # Create checkpoint directory
    checkpoint_dir = "checkpoints/CSDI"
    os.makedirs(checkpoint_dir, exist_ok=True)
    print(f"Created checkpoint directory: {checkpoint_dir}")
    
    # Load and analyze dataset
    print(f"Loading dataset from: {args.data_path}")
    dataset = LoRACSDIDataset(
        data_path=args.data_path,
        seq_length=config['data']['seq_length'],
        missing_ratio_range=(0.0, 1.0),
        normalize=config['data']['normalize'],
        use_pairwise=not args.no_pairwise
    )
    
    print(f"Dataset loaded successfully!")
    print(f"  - Number of sequences: {len(dataset)}")
    print(f"  - Using pairwise topology: {not args.no_pairwise}")
    
    if not args.no_pairwise:
        print("  - Training on pairwise normal data with CU-DU topology")
        if hasattr(dataset, 'sequence_pairs') and dataset.sequence_pairs:
            unique_pairs = set(dataset.sequence_pairs)
            print(f"  - Found {len(unique_pairs)} unique CU-DU pairs: {unique_pairs}")
    
    # Get sample to determine data dimensions
    sample = dataset[0]
    n_features = sample['observed_data'].shape[-1]
    config['target_dim'] = n_features
    
    print(f"  - Sequence length: {sample['observed_data'].shape[0]}")
    print(f"  - Number of features: {n_features}")
    
    # Setup missing ratio ranges
    # Use default missing ranges from config
    missing_ranges = [tuple(r) for r in config['missing_ranges']]
    print(f"Using missing ranges: {len(missing_ranges)} ranges")
    
    # Initialize trainer
    trainer = CustomCSSDITrainer(config=config, device=device, patience=5)
    
    # Create timestamp for this training run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Set up checkpoint directory
    checkpoint_dir = "checkpoints/CSDI"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Set up paths
    base_model_dir = checkpoint_dir
    lora_adapters_dir = checkpoint_dir
    
    try:
        if args.only_base:
            print("\n" + "="*50)
            print("TRAINING BASE MODEL ONLY")
            print("="*50)
            
            base_model = trainer.train_base_model(
                dataset=dataset,
                save_dir=checkpoint_dir,
                missing_ratio_range=(0.0, 1.0)
            )
            
            base_model_path = os.path.join(checkpoint_dir, "base_model.pth")
            print(f"\nBase model training completed!")
            print(f"Model saved at: {base_model_path}")
            
            # For base model only training, still determine threshold
            print("\nDetermining optimal imputation threshold...")
            optimal_threshold = determine_imputation_threshold(
                trainer=trainer,
                dataset=dataset,
                config=config,
                device=device,
                checkpoint_dir=checkpoint_dir,
                n_samples=100
            )
            
            # Update config with the determined threshold
            config['anomaly_detection']['threshold'] = float(optimal_threshold)
            
            # Save updated config
            config_file_path = args.config_path
            with open(config_file_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False, indent=2)
            print(f"Updated config saved with threshold {optimal_threshold:.4f}: {config_file_path}")
            
        else:
            print("\n" + "="*50)
            print("TRAINING BASE MODEL + LORA ADAPTERS")
            print("="*50)
            
            # Train base model first
            base_model = trainer.train_base_model(
                dataset=dataset,
                save_dir=checkpoint_dir,
                missing_ratio_range=(0.0, 1.0)
            )
            
            base_model_path = os.path.join(checkpoint_dir, "base_model.pth")
            
            # Fine-tune LoRA adapters for each missing ratio range
            lora_paths = []
            for missing_range in missing_ranges:
                print(f"\n=== Fine-tuning LoRA for missing ratio range: {missing_range} ===")
                
                lora_path = trainer.fine_tune_lora(
                    dataset=dataset,
                    missing_ratio_range=missing_range,
                    save_dir=checkpoint_dir,
                    base_model_path=base_model_path,
                    epochs=config['lora']['epochs']
                )
                lora_paths.append(lora_path)
            
            final_lora_dir = checkpoint_dir
            
            print("\n" + "="*50)
            print("TRAINING COMPLETED SUCCESSFULLY!")
            print("="*50)
            print(f"Base model: {base_model_path}")
            print(f"LoRA adapters: {final_lora_dir}")
            print(f"LoRA adapter files: {len(lora_paths)} adapters saved")
            
            # Determine optimal imputation threshold using validation
            print("\nDetermining optimal imputation threshold...")
            optimal_threshold = determine_imputation_threshold(
                trainer=trainer,
                dataset=dataset,
                config=config,
                device=device,
                checkpoint_dir=checkpoint_dir,
                n_samples=100
            )
            
            # Update config with the determined threshold
            config['anomaly_detection']['threshold'] = float(optimal_threshold)
            
            # Save updated config
            config_file_path = args.config_path
            with open(config_file_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False, indent=2)
            print(f"Updated config saved with threshold {optimal_threshold:.4f}: {config_file_path}")
        
        # Save training configuration for reference
        config_save_path = os.path.join(checkpoint_dir, "training_config.yaml")
        with open(config_save_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, indent=2)
        print(f"Training config saved: {config_save_path}")
        
        # Print summary
        print("\n" + "="*50)
        print("TRAINING SUMMARY")
        print("="*50)
        print(f"Dataset: {args.data_path}")
        print(f"Sequences: {len(dataset)}")
        print(f"Features: {n_features}")
        print(f"Device: {device}")
        print(f"Base epochs: {config['train']['epochs']}")
        if not args.only_base:
            print(f"LoRA epochs: {config['lora']['epochs']}")
            print(f"Missing ranges: {len(missing_ranges)}")
        print(f"Timestamp: {timestamp}")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()