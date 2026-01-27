#!/usr/bin/env python3
"""
Training script for Custom CSDI with LoRA Fine-tuning
=====================================================

This script provides an easy-to-use interface for training the Custom CSDI model
with LoRA adapters for different missing value ranges.

Usage:
    python FINAL_Custom_CSDI.py --data_path dataset/normal_3cu4_4du4.csv
    python FINAL_Custom_CSDI.py --data_path dataset/normal_3cu4_4du4.csv --quick_train
"""

import os
import sys
import argparse
import yaml
import torch
from datetime import datetime

# Add the current directory to the path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.CUSTOM_CSDI import LoRACSDIDataset, CustomCSSDITrainer, load_config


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
    parser.add_argument('--data_path', type=str, required=True, default='dataset/normal_3cu4_4du4.csv',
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
    parser.add_argument('--force_retrain', action='store_true',
                       help='Force retraining even if models already exist')
    parser.add_argument('--early_stopping_patience', type=int, default=5,
                       help='Number of epochs to wait for improvement before early stopping (default: 5)')
    parser.add_argument('--min_delta', type=float, default=1e-4,
                       help='Minimum change in loss to qualify as an improvement (default: 1e-4)')
    
    args = parser.parse_args()
    
    # Validate data path
    if not os.path.exists(args.data_path):
        print(f"Error: Data file not found: {args.data_path}")
        return
    
    # Set device
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        if gpu_count > 1:
            device = torch.device("cuda:0")  # Use first GPU as primary for DataParallel
            print(f"✅ Multiple GPUs Detected: {gpu_count} GPUs")
            print(f"   - Primary GPU: {torch.cuda.get_device_name(0)}")
            for i in range(1, gpu_count):
                print(f"   - GPU {i}: {torch.cuda.get_device_name(i)}")
            USE_MULTI_GPU = True
        else:
            device = torch.device(f'cuda:{args.gpu_id}')
            print(f"✅ Single GPU Detected: {torch.cuda.get_device_name(args.gpu_id)}")
            USE_MULTI_GPU = False
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device('cpu')
        print("⚠️ No GPU detected. Running on CPU.")
        USE_MULTI_GPU = False
    
    # Load configuration
    print("Loading configuration...")
    config = load_custom_config(args.config_path)
    
    # Add early stopping configuration
    config['early_stopping_patience'] = args.early_stopping_patience
    config['min_delta'] = args.min_delta
    
    # Adjust for quick training if requested
    if args.quick_train:
        print("Quick training mode enabled")
        config['train']['epochs'] = 2
        config['lora']['epochs'] = 2
        config['train']['itr_per_epoch'] = 5
    
    # Setup directories
    setup_directories(config)
    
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
    trainer = CustomCSSDITrainer(config=config, device=device, use_multi_gpu=USE_MULTI_GPU)
    
    # Print early stopping configuration
    print(f"\nEarly stopping patience: {config['early_stopping_patience']} epochs")
    print(f"Minimum delta for improvement: {config['min_delta']}")
    if args.force_retrain:
        print("Force retrain mode: Will retrain even if models exist")
    else:
        print("Skip existing models: Will skip training if models already exist")
    
    # Create timestamp for this training run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Set up paths with timestamp
    base_model_dir = os.path.join(config['paths']['base_model_dir'], timestamp)
    # lora_adapters_dir = os.path.join(config['paths']['lora_adapters_dir'], timestamp)
    
    os.makedirs(base_model_dir, exist_ok=True)
    # os.makedirs(lora_adapters_dir, exist_ok=True)
    
    try:
        if args.only_base:
            print("\n" + "="*50)
            print("TRAINING BASE MODEL ONLY")
            print("="*50)
            
            base_model = trainer.train_base_model(
                dataset=dataset,
                save_dir=base_model_dir,
                missing_ratio_range=(0.0, 1.0),
                force_retrain=args.force_retrain
            )
            
            base_model_path = os.path.join(base_model_dir, "CSDI_base_model.pth")
            print(f"\nBase model training completed!")
            print(f"Model saved at: {base_model_path}")
            
        else:
            print("\n" + "="*50)
            print("TRAINING BASE MODEL + LORA ADAPTERS")
            print("="*50)
            
            # Train base model and LoRA adapters
            base_model_path, final_lora_dir = trainer.train_multiple_lora_adapters(
                dataset=dataset,
                missing_ratio_ranges=missing_ranges,
                save_dir=config['paths']['base_model_dir'],
                base_epochs=config['train']['epochs'],
                lora_epochs=config['lora']['epochs'],
                force_retrain=args.force_retrain
            )
            
            print("\n" + "="*50)
            print("TRAINING COMPLETED SUCCESSFULLY!")
            print("="*50)
            print(f"Base model: {base_model_path}")
            print(f"LoRA adapters: {final_lora_dir}")
        
        # Save training configuration for reference
        config_save_path = os.path.join(base_model_dir, "training_config.yaml")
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