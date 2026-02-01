import os
import time
import json
import pickle
import numpy as np
import pandas as pd
import torch
import psutil
import gc
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Import required libraries for different model types
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import StandardScaler
import torch.nn as nn

# Import actual models from existing files
try:
    import sys
    sys.path.append('.')
    sys.path.append('./models')
    
    # Import PyTorch models from models directory
    from models.Context_AE import LSTMAutoEncoder as ContextAutoEncoder
    from models.expert_Context_AE import ExpertLSTMAutoEncoder
    from models.JVGAN import JointVAE, JVGAN, Discriminator
    from models.efficient_TSAE import EfficientTSAE
    from models.models import BaseVAE
    
    # Import from FINAL files for additional models
    try:
        from FINAL_TSAE import EfficientTSAE as FINAL_TSAE
    except ImportError:
        FINAL_TSAE = None
        
    try:
        from FINAL_EXPERT_AE_GMM import ExpertLSTMAutoEncoder as Expert_AE_GMM
        from FINAL_EXPERT_AE_GMM import GaussianMixture as GMM_Component
    except ImportError:
        Expert_AE_GMM = None
        GMM_Component = None
        
    try:
        from FINAL_Raw_GMM_AE_Gating import *
    except ImportError:
        pass
    
    # Import from main files as fallback
    try:
        from FINAL_Auto_Encoder import SimpleAutoEncoder
    except ImportError:
        print("Warning: Could not import SimpleAutoEncoder from FINAL_Auto_Encoder")
        SimpleAutoEncoder = None
    
    print("Successfully imported models from models directory")
    
except ImportError as e:
    print(f"Warning: Could not import some models from models directory: {e}")
    print("Using fallback model definitions...")
    
    # Define fallback models only if imports fail
    ContextAutoEncoder = None
    ExpertLSTMAutoEncoder = None
    JointVAE = None
    JVGAN = None
    EfficientTSAE = None
    SimpleAutoEncoder = None

# ===============================
# FALLBACK MODEL DEFINITIONS
# ===============================

class FallbackSimpleAutoEncoder(nn.Module):
    """Fallback Simple AutoEncoder if import fails"""
    def __init__(self, input_dim):
        super(FallbackSimpleAutoEncoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 16),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

class FallbackExpertLSTMAutoEncoder(nn.Module):
    """Fallback Expert LSTM AutoEncoder if import fails"""
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super(FallbackExpertLSTMAutoEncoder, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Encoder
        self.encoder_lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                                   batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        
        # Decoder
        self.decoder_lstm = nn.LSTM(hidden_size, hidden_size, num_layers, 
                                   batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        self.output_layer = nn.Linear(hidden_size, input_size)
    
    def forward(self, x):
        # Encoder
        encoded, (hidden, cell) = self.encoder_lstm(x)
        
        # Use the last hidden state for decoding
        encoded = encoded[:, -1:, :]  # Take last time step
        
        # Decoder
        decoded, _ = self.decoder_lstm(encoded.repeat(1, x.size(1), 1))
        output = self.output_layer(decoded)
        
        return output

# ===============================
# CONFIGURATION
# ===============================

# Model Categories
CPU_COMPATIBLE_MODELS = {
    'Random_Forest_Supervised': {
        'file': 'FINAL_Random_Forest_Supervised.py',
        'type': 'sklearn',
        'model_class': 'RandomForestClassifier',
        'input_shape': 'flattened'
    },
    'XGBoost_Supervised': {
        'file': 'FINAL_xGBoost_Supervised.py',
        'type': 'xgboost',
        'model_class': 'XGBClassifier',
        'input_shape': 'flattened'
    },
    'Isolation_Forest': {
        'file': 'FINAL_Isolation_Forest_Context.py',
        'type': 'sklearn',
        'model_class': 'IsolationForest',
        'input_shape': 'flattened'
    },
    'BGMM': {
        'file': 'FINAL_BGMM.py',
        'type': 'sklearn',
        'model_class': 'BayesianGaussianMixture',
        'input_shape': 'flattened'
    },
    'GMM_Standard': {
        'file': 'FINAL_EXPERT_AE_GMM.py',
        'type': 'sklearn',
        'model_class': 'GaussianMixture',
        'input_shape': 'flattened'
    }
}

GPU_COMPATIBLE_MODELS = {
    'Simple_AutoEncoder': {
        'file': 'FINAL_Auto_Encoder.py',
        'type': 'pytorch',
        'model_class': 'SimpleAutoEncoder',
        'input_shape': 'flattened'
    },
    'Expert_Context_AE': {
        'file': 'models/expert_Context_AE.py',
        'type': 'pytorch',
        'model_class': 'ExpertLSTMAutoEncoder',
        'input_shape': 'sequence'
    },
    'Context_AE': {
        'file': 'models/Context_AE.py',
        'type': 'pytorch',
        'model_class': 'ContextAutoEncoder',
        'input_shape': 'sequence'
    },
    'TSAE': {
        'file': 'models/efficient_TSAE.py',
        'type': 'pytorch',
        'model_class': 'EfficientTSAE',
        'input_shape': 'cnn_sequence'
    },
    'JVGAN': {
        'file': 'models/JVGAN.py',
        'type': 'pytorch',
        'model_class': 'JointVAE',
        'input_shape': 'cnn_sequence'
    },
    'Expert_AE_GMM': {
        'file': 'FINAL_EXPERT_AE_GMM.py',
        'type': 'pytorch_hybrid',
        'model_class': 'ExpertLSTMAutoEncoder+GMM',
        'input_shape': 'sequence'
    },
    'Raw_GMM_AE_Gating': {
        'file': 'FINAL_Raw_GMM_AE_Gating.py',
        'type': 'pytorch_hybrid',
        'model_class': 'GMM+AE+Gating',
        'input_shape': 'sequence'
    }
}

# Test configurations
TIME_STEPS = 10
N_FEATURES = 100  # Approximate number of features after preprocessing
BATCH_SIZES = [1, 8, 16, 32, 64]
N_ITERATIONS = 100  # Number of iterations for timing

# Device configuration
DEVICE_CPU = torch.device('cpu')
DEVICE_GPU = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Available devices:")
print(f"  CPU: {DEVICE_CPU}")
print(f"  GPU: {DEVICE_GPU}")
print(f"  GPU Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU Name: {torch.cuda.get_device_name()}")
    print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# ===============================
# UTILITY FUNCTIONS
# ===============================

def get_memory_usage():
    """Get current memory usage in MB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024

def get_gpu_memory_usage():
    """Get current GPU memory usage in MB"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0

def generate_sample_data(batch_size, time_steps, n_features, input_shape='sequence'):
    """Generate sample data for testing"""
    if input_shape == 'flattened':
        return np.random.randn(batch_size, time_steps * n_features).astype(np.float32)
    elif input_shape in ['sequence', 'cnn_sequence']:
        return np.random.randn(batch_size, time_steps, n_features).astype(np.float32)

def create_benchmark_models():
    """Create lightweight models for benchmarking based on actual model architectures"""
    models = {}
    
    print("Creating benchmark models...")
    
    # CPU Models
    cpu_model_configs = {
        'Random_Forest_Supervised': {
            'model': RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1),
            'scaler': StandardScaler(),
            'type': 'sklearn',
            'input_shape': 'flattened'
        },
        'XGBoost_Supervised': {
            'model': xgb.XGBClassifier(n_estimators=10, random_state=42, n_jobs=1, verbosity=0),
            'scaler': StandardScaler(),
            'type': 'xgboost',
            'input_shape': 'flattened'
        },
        'Isolation_Forest': {
            'model': IsolationForest(n_estimators=10, random_state=42, n_jobs=1),
            'scaler': StandardScaler(),
            'type': 'sklearn',
            'input_shape': 'flattened'
        },
        'BGMM': {
            'model': BayesianGaussianMixture(n_components=5, random_state=42),
            'scaler': StandardScaler(),
            'type': 'sklearn',
            'input_shape': 'flattened'
        },
        'GMM_Standard': {
            'model': BayesianGaussianMixture(n_components=3, random_state=42),
            'scaler': StandardScaler(),
            'type': 'sklearn',
            'input_shape': 'flattened'
        }
    }
    
    # GPU Models (PyTorch)
    gpu_model_configs = {}
    
    # Simple AutoEncoder
    if SimpleAutoEncoder is not None:
        gpu_model_configs['Simple_AutoEncoder'] = {
            'model': SimpleAutoEncoder(TIME_STEPS * N_FEATURES),
            'scaler': StandardScaler(),
            'type': 'pytorch',
            'input_shape': 'flattened'
        }
    else:
        gpu_model_configs['Simple_AutoEncoder'] = {
            'model': FallbackSimpleAutoEncoder(TIME_STEPS * N_FEATURES),
            'scaler': StandardScaler(),
            'type': 'pytorch',
            'input_shape': 'flattened'
        }
    
    # Expert Context AE
    if ExpertLSTMAutoEncoder is not None:
        gpu_model_configs['Expert_Context_AE'] = {
            'model': ExpertLSTMAutoEncoder(seq_len=TIME_STEPS, n_features=N_FEATURES, dropout_rate=0.2, temporal_downsample_factor=2),
            'scaler': StandardScaler(),
            'type': 'pytorch',
            'input_shape': 'sequence'
        }
    else:
        gpu_model_configs['Expert_Context_AE'] = {
            'model': FallbackExpertLSTMAutoEncoder(N_FEATURES, hidden_size=32, num_layers=1),
            'scaler': StandardScaler(),
            'type': 'pytorch',
            'input_shape': 'sequence'
        }
    
    # Context AE
    if ContextAutoEncoder is not None:
        # For Context AE, we need to check the exact parameters it expects
        try:
            gpu_model_configs['Context_AE'] = {
                'model': ContextAutoEncoder(seq_len=TIME_STEPS, n_features=N_FEATURES, dropout_rate=0.2),
                'scaler': StandardScaler(),
                'type': 'pytorch',
                'input_shape': 'sequence'
            }
        except Exception as e:
            print(f"    Warning: Could not create Context_AE with ContextAutoEncoder: {e}")
            # If ContextAutoEncoder fails, try with LSTMAutoEncoder
            try:
                if LSTMAutoEncoder is not None:
                    gpu_model_configs['Context_AE'] = {
                        'model': LSTMAutoEncoder(seq_len=TIME_STEPS, n_features=N_FEATURES, dropout_rate=0.2),
                        'scaler': StandardScaler(),
                        'type': 'pytorch',
                        'input_shape': 'sequence'
                    }
                else:
                    gpu_model_configs['Context_AE'] = {
                        'model': FallbackContextAutoEncoder(N_FEATURES, hidden_size=32, num_layers=1),
                        'scaler': StandardScaler(),
                        'type': 'pytorch',
                        'input_shape': 'sequence'
                    }
            except Exception as e2:
                print(f"    Warning: Could not create Context_AE with fallbacks: {e2}")
                gpu_model_configs['Context_AE'] = {
                    'model': FallbackExpertLSTMAutoEncoder(N_FEATURES, hidden_size=32, num_layers=1),
                    'scaler': StandardScaler(),
                    'type': 'pytorch',
                    'input_shape': 'sequence'
                }
    else:
        gpu_model_configs['Context_AE'] = {
            'model': FallbackExpertLSTMAutoEncoder(N_FEATURES, hidden_size=32, num_layers=1),
            'scaler': StandardScaler(),
            'type': 'pytorch',
            'input_shape': 'sequence'
        }
    
    # TSAE (EfficientTSAE)
    if EfficientTSAE is not None:
        try:
            # EfficientTSAE expects image-like input for CNN processing
            gpu_model_configs['TSAE'] = {
                'model': EfficientTSAE(in_channels=1, height=TIME_STEPS, width=N_FEATURES, dropout_rate=0.2),
                'scaler': StandardScaler(),
                'type': 'pytorch',
                'input_shape': 'cnn_sequence'  # Special marker for CNN-based sequence models
            }
        except Exception as e:
            print(f"    Warning: Could not create TSAE with expected parameters: {e}")
            gpu_model_configs['TSAE'] = {
                'model': FallbackExpertLSTMAutoEncoder(N_FEATURES, hidden_size=32, num_layers=1),
                'scaler': StandardScaler(),
                'type': 'pytorch',
                'input_shape': 'sequence'
            }
    else:
        gpu_model_configs['TSAE'] = {
            'model': FallbackExpertLSTMAutoEncoder(N_FEATURES, hidden_size=32, num_layers=1),
            'scaler': StandardScaler(),
            'type': 'pytorch',
            'input_shape': 'sequence'
        }
    
    # JVGAN (JointVAE)
    if JointVAE is not None:
        try:
            # JointVAE expects image input parameters
            gpu_model_configs['JVGAN'] = {
                'model': JointVAE(in_channels=1, latent_dim=16, categorical_dim=10, 
                                 height=TIME_STEPS, width=N_FEATURES),
                'scaler': StandardScaler(),
                'type': 'pytorch',
                'input_shape': 'cnn_sequence'  # Special marker for CNN-based sequence models
            }
        except Exception as e:
            print(f"    Warning: Could not create JVGAN with expected parameters: {e}")
            gpu_model_configs['JVGAN'] = {
                'model': FallbackExpertLSTMAutoEncoder(N_FEATURES, hidden_size=32, num_layers=1),
                'scaler': StandardScaler(),
                'type': 'pytorch',
                'input_shape': 'sequence'
            }
    else:
        gpu_model_configs['JVGAN'] = {
            'model': FallbackExpertLSTMAutoEncoder(N_FEATURES, hidden_size=32, num_layers=1),
            'scaler': StandardScaler(),
            'type': 'pytorch',
            'input_shape': 'sequence'
        }
    
    # Expert_AE_GMM (Hybrid model)
    if ExpertLSTMAutoEncoder is not None:
        try:
            # Simplified hybrid model for benchmarking
            gpu_model_configs['Expert_AE_GMM'] = {
                'model': ExpertLSTMAutoEncoder(seq_len=TIME_STEPS, n_features=N_FEATURES, dropout_rate=0.1),
                'scaler': StandardScaler(),
                'type': 'pytorch',
                'input_shape': 'sequence'
            }
        except Exception as e:
            print(f"    Warning: Could not create Expert_AE_GMM: {e}")
            gpu_model_configs['Expert_AE_GMM'] = {
                'model': FallbackExpertLSTMAutoEncoder(N_FEATURES, hidden_size=32, num_layers=1),
                'scaler': StandardScaler(),
                'type': 'pytorch',
                'input_shape': 'sequence'
            }
    else:
        gpu_model_configs['Expert_AE_GMM'] = {
            'model': FallbackExpertLSTMAutoEncoder(N_FEATURES, hidden_size=32, num_layers=1),
            'scaler': StandardScaler(),
            'type': 'pytorch',
            'input_shape': 'sequence'
        }
    
    # Raw_GMM_AE_Gating (Simplified as AE for benchmarking)
    if ExpertLSTMAutoEncoder is not None:
        try:
            gpu_model_configs['Raw_GMM_AE_Gating'] = {
                'model': ExpertLSTMAutoEncoder(seq_len=TIME_STEPS, n_features=N_FEATURES, dropout_rate=0.15),
                'scaler': StandardScaler(),
                'type': 'pytorch',
                'input_shape': 'sequence'
            }
        except Exception as e:
            print(f"    Warning: Could not create Raw_GMM_AE_Gating: {e}")
            gpu_model_configs['Raw_GMM_AE_Gating'] = {
                'model': FallbackExpertLSTMAutoEncoder(N_FEATURES, hidden_size=32, num_layers=1),
                'scaler': StandardScaler(),
                'type': 'pytorch',
                'input_shape': 'sequence'
            }
    else:
        gpu_model_configs['Raw_GMM_AE_Gating'] = {
            'model': FallbackExpertLSTMAutoEncoder(N_FEATURES, hidden_size=32, num_layers=1),
            'scaler': StandardScaler(),
            'type': 'pytorch',
            'input_shape': 'sequence'
        }
    
    # Combine all models
    all_model_configs = {**cpu_model_configs, **gpu_model_configs}
    
    # Train models with dummy data
    for name, model_info in all_model_configs.items():
        print(f"  Initializing {name}...")
        
        try:
            # Generate training data
            if model_info['input_shape'] == 'flattened':
                X_train = generate_sample_data(1000, TIME_STEPS, N_FEATURES, 'flattened')
            elif model_info['input_shape'] in ['sequence', 'cnn_sequence']:
                X_train = generate_sample_data(1000, TIME_STEPS, N_FEATURES, 'sequence')
                X_train_flat = X_train.reshape(1000, -1)  # For scaler
            
            # Fit scaler
            if model_info['input_shape'] == 'flattened':
                model_info['scaler'].fit(X_train)
                X_scaled = model_info['scaler'].transform(X_train)
            elif model_info['input_shape'] in ['sequence', 'cnn_sequence']:
                model_info['scaler'].fit(X_train_flat)
                X_scaled = X_train  # Will scale later
            
            # Train model
            if model_info['type'] in ['sklearn', 'xgboost']:
                if 'Supervised' in name:
                    # Supervised models need labels
                    y_train = np.random.choice([0, 1], size=1000, p=[0.8, 0.2])
                    model_info['model'].fit(X_scaled, y_train)
                else:
                    # Unsupervised models
                    model_info['model'].fit(X_scaled)
            
            elif model_info['type'] == 'pytorch' or model_info['type'] == 'pytorch_hybrid':
                # Simple training for PyTorch models (including hybrid models)
                model = model_info['model']
                model.train()
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                criterion = nn.MSELoss()
                
                for epoch in range(3):  # Quick training
                    try:
                        if model_info['input_shape'] == 'flattened':
                            X_batch = torch.FloatTensor(X_scaled[:32])
                            target = X_batch
                        else:
                            # Scale sequence data
                            X_batch_flat = X_scaled[:32].reshape(32, -1)
                            X_batch_scaled = model_info['scaler'].transform(X_batch_flat)
                            
                            # Handle different input shapes for CNN vs RNN models
                            if 'TSAE' in name or 'JVGAN' in name:
                                # CNN models expect (batch, channels, height, width)
                                X_batch = torch.FloatTensor(X_batch_scaled.reshape(32, 1, TIME_STEPS, N_FEATURES))
                                target = X_batch
                            else:
                                # RNN models expect (batch, seq_len, features)
                                X_batch = torch.FloatTensor(X_batch_scaled.reshape(32, TIME_STEPS, N_FEATURES))
                                target = X_batch
                        
                        optimizer.zero_grad()
                        output = model(X_batch)
                        loss = criterion(output, target)
                        loss.backward()
                        optimizer.step()
                    except Exception as e:
                        print(f"    Warning: Training issue for {name}: {e}")
                        break
                
                model.eval()
            
            models[name] = model_info
            
        except Exception as e:
            print(f"    Error initializing {name}: {e}")
            continue
    
    print(f"Successfully initialized {len(models)} models")
    return models

def benchmark_model_inference(model_info, model_name, batch_size, device='cpu'):
    """Benchmark a single model's inference time"""
    model = model_info['model']
    scaler = model_info['scaler']
    model_type = model_info['type']
    input_shape = model_info['input_shape']
    
    # Generate test data
    X_test = generate_sample_data(batch_size, TIME_STEPS, N_FEATURES, input_shape)
    
    # Memory before
    mem_before = get_memory_usage()
    gpu_mem_before = get_gpu_memory_usage()
    
    times = []
    
    try:
        # Preprocessing
        if input_shape == 'flattened':
            X_scaled = scaler.transform(X_test)
        elif input_shape in ['sequence', 'cnn_sequence']:
            X_test_flat = X_test.reshape(batch_size, -1)
            X_test_scaled_flat = scaler.transform(X_test_flat)
            X_scaled = X_test_scaled_flat.reshape(batch_size, TIME_STEPS, N_FEATURES)
        
        # Model-specific preparation
        if model_type == 'pytorch' or model_type == 'pytorch_hybrid':
            model.eval()
            
            # Handle input reshaping for different model architectures
            if 'TSAE' in model_name or 'JVGAN' in model_name:
                # CNN models expect (batch, channels, height, width)
                X_reshaped = X_scaled.reshape(batch_size, 1, TIME_STEPS, N_FEATURES)
            else:
                # Regular sequence models
                X_reshaped = X_scaled
            
            # Force model to the correct device
            if device == 'gpu' and torch.cuda.is_available():
                model = model.to(DEVICE_GPU)
                X_input = torch.FloatTensor(X_reshaped).to(DEVICE_GPU)
            else:
                # Force to CPU regardless of device parameter for consistency
                model = model.to(DEVICE_CPU)
                X_input = torch.FloatTensor(X_reshaped).to(DEVICE_CPU)
        else:
            X_input = X_scaled
        
        # Warmup iterations
        for _ in range(10):
            try:
                if model_type == 'pytorch' or model_type == 'pytorch_hybrid':
                    with torch.no_grad():
                        _ = model(X_input)
                elif model_type in ['sklearn', 'xgboost']:
                    if hasattr(model, 'decision_function'):
                        _ = model.decision_function(X_input)
                    elif hasattr(model, 'predict_proba'):
                        _ = model.predict_proba(X_input)
                    else:
                        _ = model.predict(X_input)
            except Exception as warmup_error:
                # Skip problematic warmup iterations
                continue
        
        # Actual timing iterations
        successful_iterations = 0
        for i in range(N_ITERATIONS):
            try:
                if device == 'gpu' and torch.cuda.is_available() and (model_type == 'pytorch' or model_type == 'pytorch_hybrid'):
                    torch.cuda.synchronize()
                
                start_time = time.time()
                
                if model_type == 'pytorch' or model_type == 'pytorch_hybrid':
                    with torch.no_grad():
                        output = model(X_input)
                elif model_type in ['sklearn', 'xgboost']:
                    if hasattr(model, 'decision_function'):
                        output = model.decision_function(X_input)
                    elif hasattr(model, 'predict_proba'):
                        output = model.predict_proba(X_input)
                    else:
                        output = model.predict(X_input)
                
                if device == 'gpu' and torch.cuda.is_available() and (model_type == 'pytorch' or model_type == 'pytorch_hybrid'):
                    torch.cuda.synchronize()
                
                end_time = time.time()
                times.append(end_time - start_time)
                successful_iterations += 1
                
            except Exception as iter_error:
                # Skip failed iterations but continue
                continue
        
        # Check if we have enough successful iterations
        if successful_iterations < 10:
            raise Exception(f"Too few successful iterations: {successful_iterations}/{N_ITERATIONS}")
        
        # Memory after
        mem_after = get_memory_usage()
        gpu_mem_after = get_gpu_memory_usage()
        
        # Calculate statistics
        avg_time = np.mean(times)
        std_time = np.std(times)
        min_time = np.min(times)
        max_time = np.max(times)
        
        # Throughput (samples per second)
        throughput = batch_size / avg_time
        
        return {
            'model_name': model_name,
            'device': device,
            'batch_size': batch_size,
            'avg_time_ms': avg_time * 1000,
            'std_time_ms': std_time * 1000,
            'min_time_ms': min_time * 1000,
            'max_time_ms': max_time * 1000,
            'throughput_samples_per_sec': throughput,
            'memory_usage_mb': mem_after - mem_before,
            'gpu_memory_usage_mb': gpu_mem_after - gpu_mem_before,
            'successful_iterations': successful_iterations,
            'success': True
        }
    
    except Exception as e:
        print(f"    Error benchmarking {model_name} on {device}: {str(e)}")
        return {
            'model_name': model_name,
            'device': device,
            'batch_size': batch_size,
            'avg_time_ms': float('inf'),
            'std_time_ms': 0,
            'min_time_ms': float('inf'),
            'max_time_ms': float('inf'),
            'throughput_samples_per_sec': 0,
            'memory_usage_mb': 0,
            'gpu_memory_usage_mb': 0,
            'successful_iterations': 0,
            'success': False,
            'error': str(e)
        }

def run_comprehensive_benchmark():
    """Run comprehensive benchmark across all models"""
    print("\n" + "="*80)
    print("COMPREHENSIVE MODEL BENCHMARK STUDY")
    print("="*80)
    
    # Load or create models
    print("\nLoading models...")
    models = create_benchmark_models()
    
    print(f"Successfully loaded {len(models)} models:")
    for model_name in models.keys():
        model_type = models[model_name]['type']
        input_shape = models[model_name]['input_shape']
        print(f"  - {model_name} ({model_type}, {input_shape})")
    
    results = []
    
    # Test each batch size
    for batch_size in BATCH_SIZES:
        print(f"\n--- Testing Batch Size: {batch_size} ---")
        
        # Test ALL models on CPU first (both CPU and GPU compatible models)
        print("\nTesting ALL Models on CPU:")
        all_models = {**CPU_COMPATIBLE_MODELS, **GPU_COMPATIBLE_MODELS}
        
        for model_name in all_models.keys():
            if model_name in models:
                print(f"  Benchmarking {model_name} on CPU...")
                result = benchmark_model_inference(
                    models[model_name], model_name, batch_size, device='cpu'
                )
                results.append(result)
                
                if result['success']:
                    print(f"    ✓ {result['avg_time_ms']:.2f}ms avg, {result['throughput_samples_per_sec']:.1f} samples/sec (iterations: {result.get('successful_iterations', 'N/A')})")
                else:
                    print(f"    ✗ Failed: {result.get('error', 'Unknown error')}")
            else:
                print(f"  Model {model_name} not available - skipped")
        
        # Test GPU-compatible models on GPU (if available)
        if torch.cuda.is_available():
            print("\nTesting GPU Models on GPU:")
            for model_name in GPU_COMPATIBLE_MODELS.keys():
                if model_name in models:
                    print(f"  Benchmarking {model_name} on GPU...")
                    result = benchmark_model_inference(
                        models[model_name], model_name, batch_size, device='gpu'
                    )
                    results.append(result)
                    
                    if result['success']:
                        print(f"    ✓ {result['avg_time_ms']:.2f}ms avg, {result['throughput_samples_per_sec']:.1f} samples/sec (iterations: {result.get('successful_iterations', 'N/A')})")
                    else:
                        print(f"    ✗ Failed: {result.get('error', 'Unknown error')}")
                else:
                    print(f"  Model {model_name} not available - skipped")
        else:
            print("\nGPU not available - skipping GPU benchmarks")
    
    return results

def analyze_and_visualize_results(results):
    """Analyze benchmark results and create visualizations"""
    print("\n" + "="*80)
    print("BENCHMARK ANALYSIS & VISUALIZATION")
    print("="*80)
    
    # Convert results to DataFrame
    df = pd.DataFrame(results)
    df_success = df[df['success'] == True].copy()
    
    if len(df_success) == 0:
        print("No successful benchmarks to analyze!")
        return
    
    print(f"\nSuccessful benchmarks: {len(df_success)}/{len(df)}")
    
    # Save detailed results
    df.to_csv("benchmark_detailed_results.csv", index=False)
    print("Detailed results saved to 'benchmark_detailed_results.csv'")
    
    # Summary statistics
    print("\n--- PERFORMANCE SUMMARY ---")
    
    # Single sample (batch_size=1) performance
    single_sample = df_success[df_success['batch_size'] == 1]
    if len(single_sample) > 0:
        print("\nSingle Sample Performance (Batch Size = 1):")
        print("-" * 60)
        print(f"{'Model':<25} {'Device':<6} {'Time (ms)':<12} {'Throughput':<15}")
        print("-" * 60)
        
        for _, row in single_sample.iterrows():
            print(f"{row['model_name']:<25} {row['device']:<6} {row['avg_time_ms']:<12.2f} {row['throughput_samples_per_sec']:<15.1f}")
    
    # Best performers by category
    print("\n--- TOP PERFORMERS ---")
    
    categories = {
        'Fastest (Low Latency)': df_success.nsmallest(5, 'avg_time_ms'),
        'Highest Throughput': df_success.nlargest(5, 'throughput_samples_per_sec'),
        'Most Memory Efficient': df_success.nsmallest(5, 'memory_usage_mb')
    }
    
    for category, data in categories.items():
        print(f"\n{category}:")
        print("-" * 50)
        for _, row in data.iterrows():
            if category == 'Fastest (Low Latency)':
                print(f"  {row['model_name']} ({row['device']}, batch={row['batch_size']}): {row['avg_time_ms']:.2f}ms")
            elif category == 'Highest Throughput':
                print(f"  {row['model_name']} ({row['device']}, batch={row['batch_size']}): {row['throughput_samples_per_sec']:.1f} samples/sec")
            else:
                print(f"  {row['model_name']} ({row['device']}, batch={row['batch_size']}): {row['memory_usage_mb']:.1f}MB")
    
    # Create visualizations
    create_benchmark_plots(df_success)

def create_benchmark_plots(df):
    """Create comprehensive benchmark visualization plots"""
    plt.style.use('default')
    
    # 1. Inference Time vs Batch Size
    plt.figure(figsize=(15, 10))
    
    # Subplot 1: CPU Performance
    plt.subplot(2, 2, 1)
    cpu_data = df[df['device'] == 'cpu']
    for model in cpu_data['model_name'].unique():
        model_data = cpu_data[cpu_data['model_name'] == model]
        plt.plot(model_data['batch_size'], model_data['avg_time_ms'], 
                marker='o', label=model, linewidth=2, markersize=6)
    
    plt.xlabel('Batch Size')
    plt.ylabel('Average Inference Time (ms)')
    plt.title('CPU Performance: Inference Time vs Batch Size')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    # Subplot 2: GPU Performance (if available)
    plt.subplot(2, 2, 2)
    gpu_data = df[df['device'] == 'gpu']
    if len(gpu_data) > 0:
        for model in gpu_data['model_name'].unique():
            model_data = gpu_data[gpu_data['model_name'] == model]
            plt.plot(model_data['batch_size'], model_data['avg_time_ms'], 
                    marker='s', label=model, linewidth=2, markersize=6)
        
        plt.xlabel('Batch Size')
        plt.ylabel('Average Inference Time (ms)')
        plt.title('GPU Performance: Inference Time vs Batch Size')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
    else:
        plt.text(0.5, 0.5, 'GPU Not Available', ha='center', va='center', 
                transform=plt.gca().transAxes, fontsize=16)
        plt.title('GPU Performance: Not Available')
    
    # Subplot 3: Throughput Comparison
    plt.subplot(2, 2, 3)
    single_batch = df[df['batch_size'] == 1]
    models = single_batch['model_name'].unique()
    devices = single_batch['device'].unique()
    
    x_pos = np.arange(len(models))
    width = 0.35
    
    for i, device in enumerate(devices):
        device_data = single_batch[single_batch['device'] == device]
        throughputs = []
        for model in models:
            model_data = device_data[device_data['model_name'] == model]
            if len(model_data) > 0:
                throughputs.append(model_data['throughput_samples_per_sec'].iloc[0])
            else:
                throughputs.append(0)
        
        plt.bar(x_pos + i*width, throughputs, width, 
               label=f'{device.upper()}', alpha=0.8)
    
    plt.xlabel('Models')
    plt.ylabel('Throughput (samples/sec)')
    plt.title('Single Sample Throughput Comparison')
    plt.xticks(x_pos + width/2, models, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # Subplot 4: Memory Usage
    plt.subplot(2, 2, 4)
    memory_data = df.groupby('model_name')['memory_usage_mb'].mean()
    plt.bar(range(len(memory_data)), memory_data.values, alpha=0.7)
    plt.xlabel('Models')
    plt.ylabel('Memory Usage (MB)')
    plt.title('Average Memory Usage by Model')
    plt.xticks(range(len(memory_data)), memory_data.index, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig("model_benchmark_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Benchmark comparison plot saved as 'model_benchmark_comparison.png'")
    
    # 2. Detailed Performance Heatmap
    plt.figure(figsize=(14, 8))
    
    # Create pivot table for heatmap
    pivot_data = df.pivot_table(
        index=['model_name', 'device'], 
        columns='batch_size', 
        values='avg_time_ms', 
        aggfunc='mean'
    )
    
    plt.subplot(1, 2, 1)
    sns.heatmap(pivot_data, annot=True, fmt='.1f', cmap='YlOrRd', 
                cbar_kws={'label': 'Inference Time (ms)'})
    plt.title('Inference Time Heatmap\n(Lower is Better)')
    plt.xlabel('Batch Size')
    plt.ylabel('Model + Device')
    
    # Throughput heatmap
    pivot_throughput = df.pivot_table(
        index=['model_name', 'device'], 
        columns='batch_size', 
        values='throughput_samples_per_sec', 
        aggfunc='mean'
    )
    
    plt.subplot(1, 2, 2)
    sns.heatmap(pivot_throughput, annot=True, fmt='.0f', cmap='YlGnBu', 
                cbar_kws={'label': 'Throughput (samples/sec)'})
    plt.title('Throughput Heatmap\n(Higher is Better)')
    plt.xlabel('Batch Size')
    plt.ylabel('Model + Device')
    
    plt.tight_layout()
    plt.savefig("model_performance_heatmaps.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Performance heatmaps saved as 'model_performance_heatmaps.png'")
    
    # 3. CPU vs GPU Comparison (if GPU available)
    if len(df[df['device'] == 'gpu']) > 0:
        plt.figure(figsize=(12, 6))
        
        # Compare GPU models on CPU vs GPU
        gpu_models = df[df['model_name'].isin(GPU_COMPATIBLE_MODELS.keys()) & (df['batch_size'] == 1)]
        
        if len(gpu_models) > 0:
            plt.subplot(1, 2, 1)
            models = gpu_models['model_name'].unique()
            cpu_times = []
            gpu_times = []
            
            for model in models:
                cpu_data = gpu_models[(gpu_models['model_name'] == model) & (gpu_models['device'] == 'cpu')]
                gpu_data = gpu_models[(gpu_models['model_name'] == model) & (gpu_models['device'] == 'gpu')]
                
                cpu_time = cpu_data['avg_time_ms'].iloc[0] if len(cpu_data) > 0 else 0
                gpu_time = gpu_data['avg_time_ms'].iloc[0] if len(gpu_data) > 0 else 0
                
                cpu_times.append(cpu_time)
                gpu_times.append(gpu_time)
            
            x_pos = np.arange(len(models))
            width = 0.35
            
            plt.bar(x_pos - width/2, cpu_times, width, label='CPU', alpha=0.8)
            plt.bar(x_pos + width/2, gpu_times, width, label='GPU', alpha=0.8)
            
            plt.xlabel('Models')
            plt.ylabel('Inference Time (ms)')
            plt.title('CPU vs GPU Performance\n(Single Sample)')
            plt.xticks(x_pos, models, rotation=45, ha='right')
            plt.legend()
            plt.grid(True, alpha=0.3, axis='y')
            
            # Speedup calculation
            plt.subplot(1, 2, 2)
            speedups = []
            for i in range(len(models)):
                if gpu_times[i] > 0:
                    speedup = cpu_times[i] / gpu_times[i]
                    speedups.append(speedup)
                else:
                    speedups.append(0)
            
            bars = plt.bar(models, speedups, alpha=0.7, color='green')
            plt.axhline(y=1, color='red', linestyle='--', label='No Speedup')
            plt.xlabel('Models')
            plt.ylabel('Speedup Factor (CPU Time / GPU Time)')
            plt.title('GPU Speedup Factor\n(Higher is Better)')
            plt.xticks(rotation=45, ha='right')
            plt.legend()
            plt.grid(True, alpha=0.3, axis='y')
            
            # Add value labels on bars
            for bar, speedup in zip(bars, speedups):
                height = bar.get_height()
                if height > 0:
                    plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                            f'{speedup:.1f}x', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig("cpu_vs_gpu_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("CPU vs GPU comparison plot saved as 'cpu_vs_gpu_comparison.png'")

def generate_summary_report(results):
    """Generate a comprehensive summary report"""
    df = pd.DataFrame(results)
    df_success = df[df['success'] == True].copy()
    
    report = []
    report.append("="*80)
    report.append("ANOMALY DETECTION MODELS - PERFORMANCE BENCHMARK REPORT")
    report.append("="*80)
    
    report.append(f"\nBenchmark Configuration:")
    report.append(f"  - Test Iterations: {N_ITERATIONS}")
    report.append(f"  - Batch Sizes Tested: {BATCH_SIZES}")
    report.append(f"  - Input Shape: {TIME_STEPS} time steps × {N_FEATURES} features")
    report.append(f"  - GPU Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        report.append(f"  - GPU Device: {torch.cuda.get_device_name()}")
    
    report.append(f"\nModels Tested:")
    report.append(f"  - CPU Compatible Models: {len(CPU_COMPATIBLE_MODELS)}")
    report.append(f"  - GPU Compatible Models: {len(GPU_COMPATIBLE_MODELS)}")
    report.append(f"  - Total Successful Tests: {len(df_success)}/{len(df)}")
    
    # Performance rankings
    if len(df_success) > 0:
        single_sample = df_success[df_success['batch_size'] == 1]
        
        report.append(f"\n" + "="*50)
        report.append("PERFORMANCE RANKINGS (Single Sample)")
        report.append("="*50)
        
        # Fastest models
        report.append(f"\nFastest Models (Lowest Latency):")
        fastest = single_sample.nsmallest(5, 'avg_time_ms')
        for i, (_, row) in enumerate(fastest.iterrows(), 1):
            report.append(f"  {i}. {row['model_name']} ({row['device'].upper()}): {row['avg_time_ms']:.2f}ms")
        
        # Highest throughput
        report.append(f"\nHighest Throughput:")
        highest_tp = single_sample.nlargest(5, 'throughput_samples_per_sec')
        for i, (_, row) in enumerate(highest_tp.iterrows(), 1):
            report.append(f"  {i}. {row['model_name']} ({row['device'].upper()}): {row['throughput_samples_per_sec']:.1f} samples/sec")
        
        # Model categories analysis
        report.append(f"\n" + "="*50)
        report.append("ANALYSIS BY MODEL TYPE")
        report.append("="*50)
        
        cpu_models = df_success[df_success['model_name'].isin(CPU_COMPATIBLE_MODELS.keys()) & (df_success['batch_size'] == 1)]
        gpu_models_cpu = df_success[df_success['model_name'].isin(GPU_COMPATIBLE_MODELS.keys()) & (df_success['device'] == 'cpu') & (df_success['batch_size'] == 1)]
        gpu_models_gpu = df_success[df_success['model_name'].isin(GPU_COMPATIBLE_MODELS.keys()) & (df_success['device'] == 'gpu') & (df_success['batch_size'] == 1)]
        
        if len(cpu_models) > 0:
            report.append(f"\nCPU-Optimized Models (sklearn/xgboost):")
            report.append(f"  - Number of models: {len(cpu_models)}")
            report.append(f"  - Average Inference Time: {cpu_models['avg_time_ms'].mean():.2f}ms")
            report.append(f"  - Average Throughput: {cpu_models['throughput_samples_per_sec'].mean():.1f} samples/sec")
            report.append(f"  - Best Performer: {cpu_models.loc[cpu_models['avg_time_ms'].idxmin(), 'model_name']}")
            report.append(f"  - Models tested: {', '.join(cpu_models['model_name'].unique())}")
        
        if len(gpu_models_cpu) > 0:
            report.append(f"\nDeep Learning Models (on CPU):")
            report.append(f"  - Number of models: {len(gpu_models_cpu)}")
            report.append(f"  - Average Inference Time: {gpu_models_cpu['avg_time_ms'].mean():.2f}ms")
            report.append(f"  - Average Throughput: {gpu_models_cpu['throughput_samples_per_sec'].mean():.1f} samples/sec")
            report.append(f"  - Best Performer: {gpu_models_cpu.loc[gpu_models_cpu['avg_time_ms'].idxmin(), 'model_name']}")
            report.append(f"  - Models tested: {', '.join(gpu_models_cpu['model_name'].unique())}")
            
            if len(gpu_models_gpu) > 0:
                report.append(f"\nDeep Learning Models (on GPU):")
                report.append(f"  - Number of models: {len(gpu_models_gpu)}")
                report.append(f"  - Average Inference Time: {gpu_models_gpu['avg_time_ms'].mean():.2f}ms")
                report.append(f"  - Average Throughput: {gpu_models_gpu['throughput_samples_per_sec'].mean():.1f} samples/sec")
                report.append(f"  - Best Performer: {gpu_models_gpu.loc[gpu_models_gpu['avg_time_ms'].idxmin(), 'model_name']}")
                report.append(f"  - Models tested: {', '.join(gpu_models_gpu['model_name'].unique())}")
                
                # GPU speedup analysis
                common_models = set(gpu_models_cpu['model_name']) & set(gpu_models_gpu['model_name'])
                if common_models:
                    report.append(f"\nGPU Acceleration Analysis:")
                    for model in common_models:
                        cpu_time = gpu_models_cpu[gpu_models_cpu['model_name'] == model]['avg_time_ms'].iloc[0]
                        gpu_time = gpu_models_gpu[gpu_models_gpu['model_name'] == model]['avg_time_ms'].iloc[0]
                        speedup = cpu_time / gpu_time
                        report.append(f"  - {model}: {speedup:.1f}x speedup")
    
    # Recommendations
    report.append(f"\n" + "="*50)
    report.append("RECOMMENDATIONS")
    report.append("="*50)
    
    if len(df_success) > 0:
        single_sample = df_success[df_success['batch_size'] == 1]
        
        # Best for real-time
        fastest_model = single_sample.loc[single_sample['avg_time_ms'].idxmin()]
        report.append(f"\nFor Real-time Applications (Low Latency):")
        report.append(f"  Recommended: {fastest_model['model_name']} on {fastest_model['device'].upper()}")
        report.append(f"  Inference Time: {fastest_model['avg_time_ms']:.2f}ms")
        report.append(f"  Throughput: {fastest_model['throughput_samples_per_sec']:.1f} samples/sec")
        
        # Best for batch processing
        highest_tp_model = single_sample.loc[single_sample['throughput_samples_per_sec'].idxmax()]
        report.append(f"\nFor Batch Processing (High Throughput):")
        report.append(f"  Recommended: {highest_tp_model['model_name']} on {highest_tp_model['device'].upper()}")
        report.append(f"  Throughput: {highest_tp_model['throughput_samples_per_sec']:.1f} samples/sec")
        report.append(f"  Inference Time: {highest_tp_model['avg_time_ms']:.2f}ms")
        
        # Best for resource-constrained
        lowest_mem_model = single_sample.loc[single_sample['memory_usage_mb'].idxmin()]
        report.append(f"\nFor Resource-Constrained Environments:")
        report.append(f"  Recommended: {lowest_mem_model['model_name']} on {lowest_mem_model['device'].upper()}")
        report.append(f"  Memory Usage: {lowest_mem_model['memory_usage_mb']:.1f}MB")
        report.append(f"  Inference Time: {lowest_mem_model['avg_time_ms']:.2f}ms")
    
    report.append(f"\n" + "="*80)
    report.append("END OF REPORT")
    report.append("="*80)
    
    # Save report
    with open("benchmark_summary_report.txt", "w") as f:
        f.write("\n".join(report))
    
    # Print report
    print("\n".join(report))
    print(f"\nDetailed report saved to 'benchmark_summary_report.txt'")

def main():
    """Main execution function"""
    print("Anomaly Detection Models - Performance Benchmark Study")
    print("=" * 60)
    
    print(f"\nSystem Information:")
    print(f"  CPU Cores: {psutil.cpu_count()}")
    print(f"  Total RAM: {psutil.virtual_memory().total / 1024**3:.1f} GB")
    print(f"  Python Process PID: {os.getpid()}")
    
    # Run benchmark
    results = run_comprehensive_benchmark()
    
    # Analyze results
    analyze_and_visualize_results(results)
    
    # Generate summary report
    generate_summary_report(results)
    
    print(f"\n" + "="*80)
    print("BENCHMARK STUDY COMPLETE!")
    print("="*80)
    print("\nGenerated Files:")
    print("  - benchmark_detailed_results.csv (Raw benchmark data)")
    print("  - benchmark_summary_report.txt (Comprehensive analysis)")
    print("  - model_benchmark_comparison.png (Performance comparison plots)")
    print("  - model_performance_heatmaps.png (Performance heatmaps)")
    if torch.cuda.is_available():
        print("  - cpu_vs_gpu_comparison.png (CPU vs GPU analysis)")

if __name__ == "__main__":
    main()
