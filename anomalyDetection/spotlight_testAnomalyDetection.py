import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import os
import glob
from tqdm import tqdm

# --- IMPORT MODELS ---
# Tries to import from scripts folder, falls back to local if needed
try:
    from scripts.JVGAN import JointVAE
    from scripts.Context_AE import LSTMAutoEncoder
except ImportError:
    from JVGAN import JointVAE
    from Context_AE import LSTMAutoEncoder

# Import data loader from your training script
try:
    from anomalyDetection import load_normal_data, NormalDataset
except ImportError:
    print("Error: Could not import load_normal_data from anomalyDetection.py")
    exit()

# --- CONFIGURATION ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 64
ANOMALY_ROOT = 'Anomaly'      # Folder containing attack data
BASELINE_DIR = 'Baseline'     # Folder containing normal data (for thresholding)
CHECKPOINT_DIR = 'checkpoints' # Folder containing .pth models

# --- IMPUTATION HELPER ---
def clean_tensor(tensor):
    """
    Replaces NaN/Inf values on the fly.
    Strategy: Replace NaN with the mean of the window. If all NaN, use 0.
    """
    if torch.isinf(tensor).any():
        tensor[torch.isinf(tensor)] = float('nan')
    
    if torch.isnan(tensor).any():
        mask = ~torch.isnan(tensor)
        if mask.any():
            window_mean = tensor[mask].mean()
            tensor = torch.nan_to_num(tensor, nan=window_mean)
        else:
            tensor = torch.nan_to_num(tensor, nan=0.0)
    return tensor

# --- CUSTOM TEST DATASET ---
class TestDataset(Dataset):
    def __init__(self, folder_path):
        self.file_data = [] 
        self.cum_lengths = []
        self.total_length = 0
        
        npy_path = os.path.join(folder_path, 'windows_100.npy')
        txt_path = os.path.join(folder_path, 'feature_columns.txt')
        
        if os.path.exists(npy_path) and os.path.exists(txt_path):
            with open(txt_path, 'r') as f:
                cols = f.read().splitlines()
            
            # Identify columns that indicate an attack
            anomaly_indices = [i for i, col in enumerate(cols) if 'anomaly_platform' in col or 'anomaly_radio' in col]
            
            # Load Data (Memory Mapped - Optimized)
            windows = np.load(npy_path, mmap_mode='r')
            
            # --- LABELING LOGIC: LAST TIMESTAMP ONLY ---
            if anomaly_indices:
                # We check only the LAST timestep (-1) of the window.
                # If that specific moment is anomalous, the label is 1.
                anom_data = windows[:, -1, anomaly_indices]
                labels = np.any(anom_data == 1, axis=1).astype(int)
            else:
                labels = np.zeros(len(windows), dtype=int)
                
            self.file_data.append((windows, labels))
            self.total_length += len(windows)
            self.cum_lengths.append(self.total_length)
        else:
            print(f"Warning: Files not found in {folder_path}")

    def __len__(self):
        return self.total_length

    def __getitem__(self, idx):
        file_idx = 0
        prev_cum = 0
        for i, cum in enumerate(self.cum_lengths):
            if idx < cum:
                file_idx = i
                break
            prev_cum = cum
            
        local_idx = idx - prev_cum
        windows, labels = self.file_data[file_idx]
        
        # Load Window (Copy ensures we can modify it if needed)
        window_np = windows[local_idx].copy()
        window = torch.tensor(window_np, dtype=torch.float32)
        
        # Apply Imputation (Fix NaNs)
        window = clean_tensor(window)
        
        label = torch.tensor(labels[local_idx], dtype=torch.long)
        return window, label

# --- SCORING FUNCTIONS ---

def get_ae_score(model, x):
    """Autoencoder Score = MSE Reconstruction Error"""
    with torch.no_grad():
        output = model(x)
        # Mean over features and time
        loss = torch.mean((output - x) ** 2, dim=(1, 2)) 
    return loss

def get_jvgan_score(model, x):
    """JVGAN Score = Reconstruction MSE + Uncertainty"""
    with torch.no_grad():
        # Prepare input for JVGAN (Flattened)
        x_in = x.unsqueeze(1)
        n_features = x.shape[2]
        x_flat = x_in.view(x_in.size(0), -1, n_features)
        
        # Normalize per instance (Standard for inference)
        mean = x_flat.mean(dim=1, keepdim=True)
        std = x_flat.std(dim=1, keepdim=True)
        x_flat = (x_flat - mean) / (std + 1e-6)
        x_in = x_flat.view_as(x_in)
        
        # Run prediction (MC Dropout for uncertainty)
        results = model.predict(x_in.to(DEVICE), n_mc_samples=5)
        
        recon = results['reconstruction_mean']
        mse = torch.mean((recon - x_in.to(DEVICE)) ** 2, dim=[1, 2, 3])
        uncertainty = torch.mean(results['reconstruction_std'], dim=[1, 2, 3])
        
        score = mse + uncertainty
    return score

def compute_threshold(model, val_indices, model_type='AE'):
    """Calculates the 99th percentile threshold using Normal Data."""
    print(f"Computing threshold for {model_type}...")
    
    # Re-use NormalDataset from training script
    dataset = NormalDataset(val_indices)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model.eval()
    scores = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Thresholding"):
            x = batch.to(DEVICE)
            
            # Normalize (Must match training preprocessing)
            x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-6)
            
            # Impute (Safety check)
            x = clean_tensor(x)

            if model_type == 'AE':
                batch_scores = get_ae_score(model, x)
            else:
                batch_scores = get_jvgan_score(model, x)
                
            scores.extend(batch_scores.cpu().numpy())
            
    threshold = np.percentile(scores, 99)
    print(f"Threshold (99th percentile): {threshold:.6f}")
    return threshold

def evaluate_folder(model, folder_name, threshold, model_type='AE'):
    """Runs inference on a specific attack folder."""
    full_path = os.path.join(ANOMALY_ROOT, folder_name)
    if not os.path.isdir(full_path): return

    # Verify data exists
    if not os.path.exists(os.path.join(full_path, 'windows_100.npy')): return
        
    print(f"\n--- Evaluating {model_type} on {folder_name} ---")
    
    dataset = TestDataset(full_path)
    if len(dataset) == 0:
        print("No data found.")
        return
        
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    all_scores = []
    all_labels = []
    
    model.eval()
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Inference"):
            x = x.to(DEVICE)
            
            # Normalize
            x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-6)
            x = clean_tensor(x)
            
            if model_type == 'AE':
                batch_scores = get_ae_score(model, x)
            else:
                batch_scores = get_jvgan_score(model, x)
            
            all_scores.extend(batch_scores.cpu().numpy())
            all_labels.extend(y.numpy())
            
    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    
    # Binary Classification
    preds = (all_scores > threshold).astype(int)
    
    # Metrics
    cm = confusion_matrix(all_labels, preds)
    acc = accuracy_score(all_labels, preds)
    f1 = f1_score(all_labels, preds, zero_division=0)
    
    print(f"Results for {folder_name}:")
    print(f"Confusion Matrix:\n{cm}")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score: {f1:.4f}")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    print("=== Starting Anomaly Detection Evaluation ===")
    
    # 1. Load Normal Data Indices (needed for Thresholding)
    print("Loading Normal Data for Baseline...")
    _, val_file_indices = load_normal_data(BASELINE_DIR, train_ratio=0.8)
    
    # Get Data Shape from a sample to initialize models correctly
    temp_ds = NormalDataset(val_file_indices)
    sample = temp_ds[0] 
    seq_len, n_features = sample.shape
    print(f"Data Shape: {seq_len} timesteps, {n_features} features")

    # 2. Load Models
    print("\nLoading Models...")
    
    # A) Context Autoencoder
    ae_model = LSTMAutoEncoder(seq_len=seq_len, n_features=n_features).to(DEVICE)
    ae_path = os.path.join(CHECKPOINT_DIR, 'best_context_ae_model.pth')
    
    if os.path.exists(ae_path):
        ae_model.load_state_dict(torch.load(ae_path, map_location=DEVICE))
        print("Context AE loaded successfully.")
    else:
        print("Warning: Context AE checkpoint not found.")
        ae_model = None

    # B) JVGAN (Fixed Init)
    # Note: We MUST pass input_size to match the training script fix
    gan_model = JointVAE(
        in_channels=1,
        input_size=(seq_len, n_features), 
        latent_dim=128,
        categorical_dim=10
    ).to(DEVICE)
    
    gan_path = os.path.join(CHECKPOINT_DIR, 'best_jvgan_model.pth')
    if os.path.exists(gan_path):
        gan_model.load_state_dict(torch.load(gan_path, map_location=DEVICE))
        print("JVGAN loaded successfully.")
    else:
        print("Warning: JVGAN checkpoint not found.")
        gan_model = None

    # 3. Calculate Thresholds
    ae_threshold = 0.0
    gan_threshold = 0.0

    if ae_model:
        ae_threshold = compute_threshold(ae_model, val_file_indices, 'AE')
    
    if gan_model:
        gan_threshold = compute_threshold(gan_model, val_file_indices, 'JVGAN')

    # 4. Iterate Anomaly Folders
    print(f"\nScanning {ANOMALY_ROOT} for test folders...")
    test_folders = []
    for root, dirs, files in os.walk(ANOMALY_ROOT):
        for d in dirs:
            rel_path = os.path.relpath(os.path.join(root, d), ANOMALY_ROOT)
            test_folders.append(rel_path)
    test_folders.sort()

    print(f"Found {len(test_folders)} folders to evaluate.")

    for folder in test_folders:
        if ae_model:
            evaluate_folder(ae_model, folder, ae_threshold, 'AE')
        if gan_model:
            evaluate_folder(gan_model, folder, gan_threshold, 'JVGAN')