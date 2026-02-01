import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
import warnings
warnings.filterwarnings('ignore')

from scripts.analysis_utils import run_comprehensive_analysis
import sys
sys.path.insert(0, '.')
from models.JVGAN import JointVAE

# Load Environment Variables
# ===============================
load_dotenv()
TIME_STEPS = int(os.getenv('JVGAN_TIME_STEP', 10))
BATCH_SIZE = int(os.getenv('JVGAN_BATCH_SIZE', 64))
THRESHOLD_PERC = float(os.getenv('JVGAN_Perc', 99.9))
NUM_EPOCHS = int(os.getenv('JVGAN_NUM_EPOCHS', 500))  # Reduced for faster execution
EARLY_STOPPING_PATIENCE = int(os.getenv('JVGAN_EARLY_STOPPING_PATIENCE', 20))
DEVICE_STR = os.getenv('JVGAN_DEVICE', 'cuda')
DEVICE = DEVICE_STR if torch.cuda.is_available() else "cpu"

print("Configuration loaded from .env:")
print(f"  TIME_STEPS: {TIME_STEPS}")
print(f"  BATCH_SIZE: {BATCH_SIZE}")
print(f"  THRESHOLD_PERC: {THRESHOLD_PERC}")
print(f"  NUM_EPOCHS: {NUM_EPOCHS}")
print(f"  EARLY_STOPPING_PATIENCE: {EARLY_STOPPING_PATIENCE}")
print(f"  DEVICE: {DEVICE}")

# ===============================
# Reproducibility (Scientific Seed)
# ===============================
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

# ===============================
# Configuration - File Paths & Pairwise Topology
# ===============================
RAW_TRAIN_FILE = "dataset/icc_normal_3cu4_4du4_udp.csv"
RAW_TEST_FILE = "dataset/icc_test_3cu4_4du4_udp_random.csv"

# Define Pairwise Topology Mapping (CU-DU pairs)
PAIRS = [
    {'cu': 'srscu0', 'du': 'srsdu0', 'pci': 'PCI-1'},
    {'cu': 'srscu0', 'du': 'srsdu1', 'pci': 'PCI-2'},
    {'cu': 'srscu1', 'du': 'srsdu2', 'pci': 'PCI-3'}
]
ALL_DUS = ['srsdu0', 'srsdu1', 'srsdu2']
ALL_PCIS = ['PCI-1', 'PCI-2', 'PCI-3']

LABEL_COLS = ['label_cu_stress', 'label_du_stress', 'label_cu_stress_type', 'label_du_stress_type']
STRESS_COLS = ['srsdu1_stressType', 'srsdu2_stressType', 'srsdu0_stressType',
               'srscu0_stressType', 'srscu1_stressType']

# ===============================
# 1. Dataset Transformer (Pairwise Division)
# ===============================
def get_metric_suffix(col_name, pattern):
    """Extract base metric name (e.g., PCI-1_dl_brate -> dl_brate)"""
    return col_name.split(pattern)[-1].strip('_')

def transform_to_pairwise(raw_df):
    """
    Transform raw wide-format O-RAN data into pairwise long-format.
    Creates one row per timestamp per CU-DU pair.
    """
    columns = raw_df.columns.tolist()
    node_cols = [c for c in columns if "node_" in c or "process_" in c]
    
    long_format_rows = []
    
    for idx, raw_row in raw_df.iterrows():
        if idx % 500 == 0:
            print(f"  Processing row {idx}/{len(raw_df)}...")
        
        for pair in PAIRS:
            new_row = {
                'Timestamp': raw_row.get('Timestamp', idx),
                'pair_id': f"{pair['cu']}_{pair['du']}"
            }
            
            # --- A. CU SIDE (Pod + Node) ---
            cu_pod_cols = [c for c in columns if pair['cu'] in c]
            for c in cu_pod_cols:
                if c in raw_row.index:
                    new_row[f"cu_cadvisor_{get_metric_suffix(c, pair['cu'])}"] = raw_row[c]
            for c in node_cols:
                if c in raw_row.index:
                    new_row[f"cu_node_{c}"] = raw_row[c]
            
            # --- B. DU SIDE (Pod + Metric Server + Node) ---
            du_pod_cols = [c for c in columns if pair['du'] in c]
            for c in du_pod_cols:
                if c in raw_row.index:
                    new_row[f"du_cadvisor_{get_metric_suffix(c, pair['du'])}"] = raw_row[c]
            
            pci_cols = [c for c in columns if pair['pci'] in c]
            for c in pci_cols:
                if c in raw_row.index:
                    new_row[f"du_ms_{get_metric_suffix(c, pair['pci'])}"] = raw_row[c]
            
            for c in node_cols:
                if c in raw_row.index:
                    new_row[f"du_node_{c}"] = raw_row[c]
            
            # --- C. TOPOLOGY-AWARE CONTEXT (Fine-Grained Averages) ---
            # Identify "Sibling" DUs (DUs that share the EXACT SAME CU as the current pair)
            sibling_pairs = [
                p for p in PAIRS 
                if p['cu'] == pair['cu'] and p['du'] != pair['du']
            ]
            
            other_du_names = [p['du'] for p in sibling_pairs]
            other_pci_names = [p['pci'] for p in sibling_pairs]
            
            # Add topology feature: number of other DUs connected to same CU
            new_row['topology_num_other_dus_same_cu'] = len(sibling_pairs)
            
            # Average cAdvisor metrics individually
            cad_metrics_to_avg = {}
            for d_name in other_du_names:
                for c in [col for col in columns if d_name in col and 'stress' not in col.lower()]:
                    suffix = get_metric_suffix(c, d_name)
                    if c in raw_row.index:
                        cad_metrics_to_avg.setdefault(suffix, []).append(raw_row[c])
            
            # Collect all possible cAdvisor suffixes
            all_cad_suffixes = set()
            for d in ALL_DUS:
                for c in [col for col in columns if d in col and 'stress' not in col.lower()]:
                    all_cad_suffixes.add(get_metric_suffix(c, d))
            for suffix in all_cad_suffixes:
                values = cad_metrics_to_avg.get(suffix, [])
                new_row[f"other_avg_cadvisor_{suffix}"] = np.mean(values) if values else 0
            
            # Average Metric Server metrics individually
            ms_metrics_to_avg = {}
            for p_name in other_pci_names:
                for c in [col for col in columns if p_name in col]:
                    suffix = get_metric_suffix(c, p_name)
                    if c in raw_row.index:
                        ms_metrics_to_avg.setdefault(suffix, []).append(raw_row[c])
            
            # Collect all possible MS suffixes
            all_ms_suffixes = set()
            for p in ALL_PCIS:
                for c in [col for col in columns if p in col]:
                    all_ms_suffixes.add(get_metric_suffix(c, p))
            for suffix in all_ms_suffixes:
                values = ms_metrics_to_avg.get(suffix, [])
                new_row[f"other_avg_ms_{suffix}"] = np.mean(values) if values else 0
            
            # Average Node context
            for c in node_cols:
                if c in raw_row.index:
                    new_row[f"other_avg_node_{c}"] = raw_row[c]
            
            # --- D. LABELS & STRESS ---
            cu_stress = raw_row.get(f"{pair['cu']}_stepStress", 0) if f"{pair['cu']}_stepStress" in raw_row.index else 0
            du_stress = raw_row.get(f"{pair['du']}_stepStress", 0) if f"{pair['du']}_stepStress" in raw_row.index else 0
            new_row['label_cu_stress'] = cu_stress
            new_row['label_du_stress'] = du_stress
            # Capture Stress Types
            new_row['label_cu_stress_type'] = raw_row.get(f"{pair['cu']}_stressType", 0)
            new_row['label_du_stress_type'] = raw_row.get(f"{pair['du']}_stressType", 0)
            
            long_format_rows.append(new_row)
    
    result_df = pd.DataFrame(long_format_rows)
    result_df = result_df.fillna(0)
    return result_df

# ===============================
# 2. Preprocessing & Sequence Creation (Pair-Aware)
# ===============================
# 2. Preprocessing & Sequence Creation (Pair-Aware)
# ===============================

# ===============================
# Helper: Identify Useless Counters
# ===============================
def is_useless_counter(col_name):
    """
    Returns True ONLY for Uptime metrics.
    We keep Frame Counters (_nof_ok) because diff() converts them to Rates.
    """
    col_lower = col_name.lower()
    
    # This matches: "node_time_seconds... - node_boot_time_seconds..."
    # Diff() turns this into a constant 1.0, which is noise.
    if "node_boot_time_seconds" in col_lower:
        return True
        
    return False


def load_and_preprocess(file_path, is_raw=True):
    """
    Load and preprocess data. If is_raw=True, transforms to pairwise format first.
    """
    print(f"Loading data from {file_path}...")
    raw_df = pd.read_csv(file_path)
    
    if is_raw:
        print("Transforming to pairwise format...")
        df = transform_to_pairwise(raw_df)
    else:
        df = raw_df
    
    # Anomaly is true if either CU or DU stress is active
    
    is_fault = ((df['label_cu_stress'] > 0) | (df['label_du_stress'] > 0)).astype(int)
    
    # Metadata for pairwise tracking (include stress types for analysis)
    if 'Timestamp' in df.columns:
        metadata = df[['Timestamp', 'pair_id', 'label_cu_stress_type', 'label_du_stress_type']].copy()
    else:
        metadata = df[['pair_id', 'label_cu_stress_type', 'label_du_stress_type']].copy()
    pair_ids = df['pair_id']
    
    # --- UPDATE START: Filtering Logic ---
    # 1. Standard Columns to Drop
    cols_to_drop = LABEL_COLS + ["Timestamp", "pair_id"]
    
    # 2. Identify Useless Counters (Uptime)
    feature_cols = [c for c in df.columns if c not in cols_to_drop]
    useless_cols = [c for c in feature_cols if is_useless_counter(c)]
    
    if len(useless_cols) > 0:
        print(f"  -> Dropping {len(useless_cols)} useless columns (Uptime):")
        for c in useless_cols:
            print(f"     [DROP] {c}")
        cols_to_drop.extend(useless_cols)

    # 3. Create Feature Matrix
    X = df.drop(columns=cols_to_drop, errors="ignore")
    # --- UPDATE END ---
    
    # Fill missing values and handle infinities
    X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    
    # Apply diff to capture rate changes
    X = X.diff().fillna(0).clip(lower=0)
    
    return X, is_fault, metadata, pair_ids


def create_group_aware_sequences(data, labels, pair_ids, time_steps):
    """
    Create sequences ensuring they don't cross between different CU-DU pairs.
    CRITICAL: Each window is created ONLY from data within a single pair.
    Windows from pair A will NEVER mix with data from pairs B or C.
    This maintains data integrity for pairwise anomaly detection.
    """
    X_seq, y_lab, pair_seq = [], [], []
    unique_pairs = pair_ids.unique()
    
    # Process each CU-DU pair independently
    for pair in unique_pairs:
        mask = (pair_ids == pair)
        pair_data = data[mask].reset_index(drop=True)  # Get ONLY this pair's data
        pair_labels = labels[mask].reset_index(drop=True).values  # Get ONLY this pair's labels
        
        # Only create sequences if we have enough data points for this pair
        if len(pair_data) > time_steps:
            # Create sliding windows WITHIN this pair only
            for i in range(len(pair_data) - time_steps):
                X_seq.append(pair_data.iloc[i : i + time_steps].values)
                y_lab.append(pair_labels[i + time_steps - 1])
                pair_seq.append(pair)
                
    return np.array(X_seq), np.array(y_lab), np.array(pair_seq)


def main():
    # ===============================
    # MAIN EXECUTION FUNCTION
    # ===============================
    # Load Data
    print("\n" + "="*60)
    print("LOADING AND TRANSFORMING RAW DATA TO PAIRWISE FORMAT")
    print("="*60)
    X_train_raw, y_train, train_meta, train_pairs = load_and_preprocess(RAW_TRAIN_FILE, is_raw=True)
    X_test_raw, y_test, test_meta, test_pairs = load_and_preprocess(RAW_TEST_FILE, is_raw=True)
    
    print(f"Training data shape: {X_train_raw.shape}")
    print(f"Test data shape: {X_test_raw.shape}")
    print(f"Training pairs: {train_pairs.unique()}")
    print(f"Test pairs: {test_pairs.unique()}")
    print(f"Training normal samples: {(y_train == 0).sum()}, Anomalies: {(y_train > 0).sum()}")
    print(f"Test normal samples: {(y_test == 0).sum()}, Anomalies: {(y_test > 0).sum()}")
    
    # Fit scaler on Training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    
    # Convert back to DataFrame to maintain pair grouping
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X_train_raw.columns)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_test_raw.columns)
    X_train_scaled_df['pair_id'] = train_pairs.values
    X_test_scaled_df['pair_id'] = test_pairs.values
    
    # Create Pair-Safe Sequences
    print(f"\nCreating sequences with TIME_STEPS={TIME_STEPS}...")
    X_train_seq, y_train_seq, train_seq_pairs = create_group_aware_sequences(
        X_train_scaled_df.drop(columns=['pair_id']), y_train, train_pairs, TIME_STEPS
    )
    X_test_seq, y_test_seq, test_seq_pairs = create_group_aware_sequences(
        X_test_scaled_df.drop(columns=['pair_id']), y_test, test_pairs, TIME_STEPS
    )
    
    print(f"Training sequences: {X_train_seq.shape}")
    print(f"Test sequences: {X_test_seq.shape}")
    
    # Filter normal sequences for unsupervised training
    normal_mask = (y_train_seq == 0)
    X_train_normal = X_train_seq[normal_mask]
    print(f"Normal sequences for training: {X_train_normal.shape}")
    
    # Train/Validation Split
    X_train_train, X_train_val = train_test_split(
        X_train_normal, test_size=0.2, random_state=42
    )
    print(f"Train set: {X_train_train.shape}, Validation set: {X_train_val.shape}")
    
    # Convert to Tensors
    X_train_train_tensor = torch.tensor(X_train_train, dtype=torch.float32).to(DEVICE)
    X_train_val_tensor = torch.tensor(X_train_val, dtype=torch.float32).to(DEVICE)
    X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32).to(DEVICE)
    
    # ===============================
    # 2. Initialize JointVAE Model (Imported from jvgan.py)
    # ===============================
    print("\n" + "="*60)
    print("INITIALIZING JOINT VAE MODEL")
    print("="*60)
    
    # Initialize model with channel dimension = 1 for 2D compatibility
    # Added height=64 and width=64
    model = JointVAE(in_channels=1, latent_dim=128, categorical_dim=20, height=64, width=64).to(DEVICE)
    # Adjust fully connected layers based on flattened size
    dummy_input = torch.randn(2, 1, 64, 64).to(DEVICE)
    with torch.no_grad():
        result = model.encoder(dummy_input)
        flatten_size = torch.flatten(result, start_dim=1).shape[1]
    
    model.fc_mu = nn.Linear(flatten_size, 128).to(DEVICE)
    model.fc_var = nn.Linear(flatten_size, 128).to(DEVICE)
    model.fc_z = nn.Linear(flatten_size, 20).to(DEVICE)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    # Adaptive learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    print("Model Architecture:")
    print("  Model Type: JointVAE (Generative Model)")
    print("  Input Channels: 1")
    print("  Latent Dimension: 128")
    print("  Categorical Dimension: 20")
    print(f"  Sequence Length: {TIME_STEPS}")
    print(f"  Device: {DEVICE}")
    print(f"  Total Parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"  Learning Rate Scheduler: ReduceLROnPlateau (factor=0.5, patience=5)")
    print(f"  Early Stopping Patience: {EARLY_STOPPING_PATIENCE} epochs")
    
    # ===============================
    # 3. Training
    # ===============================
    print("\n" + "="*60)
    print(f"TRAINING: {X_train_train.shape[0]} normal sequences over {NUM_EPOCHS} epochs")
    print("="*60)
    
    # Reshape for VAE: (Batch, Time_Steps, Features) -> (Batch, 1, H, W)
    # We'll resize to 64x64 for compatibility
    def reshape_for_vae(X_batch):
        """Reshape sequence batch to (Batch, 1, 64, 64) for VAE"""
        batch_size = X_batch.shape[0]
        X_reshaped = X_batch.reshape(batch_size, 1, -1, 1)
        X_reshaped = F.interpolate(X_reshaped, size=(64, 64), mode='bilinear', align_corners=False)
        return X_reshaped
    
    # Add channel dimension and prepare tensors
    X_train_train_vae = X_train_train_tensor.unsqueeze(1)  # Add channel dim
    X_train_val_vae = X_train_val_tensor.unsqueeze(1)
    X_test_vae = X_test_tensor.unsqueeze(1)
    
    loader = DataLoader(
        TensorDataset(X_train_train_vae), batch_size=BATCH_SIZE, shuffle=True
    )
    model.train()
    
    train_losses = []
    best_val_loss = float('inf')
    early_stop_counter = 0
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    for epoch in range(NUM_EPOCHS):
        epoch_loss = 0
        for (batch,) in loader:
            optimizer.zero_grad()
            
            # Resize batch to 64x64
            batch_resized = F.interpolate(batch, size=(64, 64), mode='bilinear', align_corners=False)
            
            # Forward pass
            output = model(batch_resized)
            recons = output[0]
            
            # Compute loss (reconstruction error)
            loss = F.mse_loss(recons[:, :1], batch_resized)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_epoch_loss = epoch_loss / len(loader)
        train_losses.append(avg_epoch_loss)
        
        # Validation loss for adaptive learning rate and early stopping
        model.eval()
        with torch.no_grad():
            val_resized = F.interpolate(X_train_val_vae, size=(64, 64), mode='bilinear', align_corners=False)
            val_output = model(val_resized)
            val_recons = val_output[0]
            val_loss = F.mse_loss(val_recons[:, :1], val_resized).item()
        model.train()
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
            # Save best model
            best_checkpoint_path = os.path.join(checkpoint_dir, "JVGAN_best_model_vae.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'train_loss': avg_epoch_loss
            }, best_checkpoint_path)
        else:
            early_stop_counter += 1
        
        # Checkpoint every 30 epochs
        if (epoch + 1) % 30 == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"JVGAN_checkpoint_vae_epoch_{epoch+1}.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'train_loss': avg_epoch_loss
            }, checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path}")
        
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Train Loss: {avg_epoch_loss:.6f}, Val Loss: {val_loss:.6f}, Early Stop: {early_stop_counter}/{EARLY_STOPPING_PATIENCE}")
        
        # Early stopping
        if early_stop_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            # Load best model
            best_checkpoint_path = os.path.join(checkpoint_dir, "JVGAN_best_model_vae.pt")
            checkpoint = torch.load(best_checkpoint_path, map_location=DEVICE)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Best model loaded from epoch {checkpoint['epoch']+1}")
            break
    
    print(f"\nTraining completed. Best validation loss: {best_val_loss:.6f}")
    
    # Plot training loss
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Joint VAE Training Loss (Pairwise Division)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("JVGAN_Training_Loss.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("\nTraining loss plot saved as 'JVGAN_Training_Loss.png'")
    
    # ===============================
    # 4. Validation & Threshold Optimization
    # ===============================
    # ===============================
    # 4. Validation & Threshold Optimization
    # ===============================
    print("\n" + "="*60)
    print("VALIDATION & THRESHOLD OPTIMIZATION")
    print("="*60)
    
    model.eval()
    
    # Helper function to process in batches to avoid OOM
    def process_in_batches(model, data_tensor, batch_size=64):
        reconstructions = []
        # Create a temporary loader
        loader = DataLoader(TensorDataset(data_tensor), batch_size=batch_size, shuffle=False)
        
        with torch.no_grad():
            for (batch,) in loader:
                # Resize batch to 64x64
                batch_resized = F.interpolate(batch, size=(64, 64), mode='bilinear', align_corners=False)
                output = model(batch_resized)
                # Collect reconstruction (output[0])
                reconstructions.append(output[0].cpu()) # Move to CPU to free GPU memory
                
        # Concatenate all batches
        return torch.cat(reconstructions, dim=0)
    
    # 1. Process Validation Set
    print("Processing Validation Set...")
    train_val_recon = process_in_batches(model, X_train_val_vae, batch_size=BATCH_SIZE)
    
    # 2. Process Test Set
    print("Processing Test Set...")
    test_recon = process_in_batches(model, X_test_vae, batch_size=BATCH_SIZE)
    
    # 3. Calculate MSE (Move tensors to CPU first)
    # Resize reference data to 64x64 on CPU for comparison
    val_resized_cpu = F.interpolate(X_train_val_vae.cpu(), size=(64, 64), mode='bilinear', align_corners=False)
    test_resized_cpu = F.interpolate(X_test_vae.cpu(), size=(64, 64), mode='bilinear', align_corners=False)
    
    train_val_mse = torch.mean(
        (train_val_recon[:, :1] - val_resized_cpu)**2, dim=(1, 2, 3)
    ).numpy()
    
    test_mse = torch.mean(
        (test_recon[:, :1] - test_resized_cpu)**2, dim=(1, 2, 3)
    ).numpy()
    
    
    print(f"Validation MSE - Mean: {train_val_mse.mean():.6f}, Std: {train_val_mse.std():.6f}")
    print(f"Test MSE - Mean: {test_mse.mean():.6f}, Std: {test_mse.std():.6f}")
    
    # Set threshold at specified percentile of validation normal MSE
    threshold = np.percentile(train_val_mse, THRESHOLD_PERC)
    print(f"\nThreshold set at {THRESHOLD_PERC}th percentile: {threshold:.6f}")
    
    # Make predictions
    y_pred = (test_mse > threshold).astype(int)
    
    print(f"Predictions - Normal: {(y_pred == 0).sum()}, Anomalies: {(y_pred > 0).sum()}")
    print(f"Ground Truth - Normal: {(y_test_seq == 0).sum()}, Anomalies: {(y_test_seq > 0).sum()}")
    
    # ===============================
    # 5. Global Evaluation
    # ===============================
    print("\n" + "="*60)
    print("GLOBAL CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_test_seq, y_pred, target_names=['Normal', 'Anomaly']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test_seq, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Normal', 'Anomaly'],
        yticklabels=['Normal', 'Anomaly'],
        cbar_kws={'label': 'Count'}
    )
    plt.title(f"Confusion Matrix (Threshold: {threshold:.4f})")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.savefig("JVGAN_CM_Pairwise.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Confusion matrix plot saved as 'JVGAN_CM_Pairwise.png'")
    
    # ===============================
    # 6. Pairwise & Stress Type Performance Breakdown
    # ===============================
    print("\n" + "="*60)
    print("PAIRWISE & STRESS TYPE BREAKDOWN")
    print("="*60)
    
    # --- A. ALIGN METADATA TO SEQUENCES ---
    aligned_meta_list = []
    unique_pairs = test_pairs.unique()
    
    for pair in unique_pairs:
        mask = (test_pairs == pair)
        p_meta = test_meta[mask]
        
        if len(p_meta) > TIME_STEPS:
            # Align metadata to match sequence creation logic
            sliced_meta = p_meta.iloc[TIME_STEPS-1 : -1].copy()
            aligned_meta_list.append(sliced_meta)
    
    df_analysis = pd.concat(aligned_meta_list).reset_index(drop=True)
    
    # Double check alignment length
    if len(df_analysis) != len(y_pred):
        print(f"WARNING: Alignment mismatch! Meta: {len(df_analysis)}, Preds: {len(y_pred)}")
        min_len = min(len(df_analysis), len(y_pred))
        df_analysis = df_analysis.iloc[:min_len]
        y_pred = y_pred[:min_len]
        y_test_seq = y_test_seq[:min_len]
        test_mse = test_mse[:min_len]
    
    # Add results to the analysis dataframe
    df_analysis['Actual'] = y_test_seq
    df_analysis['Predicted'] = y_pred
    df_analysis['MSE'] = test_mse
    pairwise_results = []
    stress_map = {1: 'CPU', 2: 'Memory', 3: 'Network'}
    
    # --- B. GENERATE REPORT ---
    for pair in df_analysis['pair_id'].unique():
        subset = df_analysis[df_analysis['pair_id'] == pair]
        
        print(f"\n>>> Pair: {pair}")
        print(f"    Samples: {len(subset)}")
        print(classification_report(subset['Actual'], subset['Predicted'], target_names=['Normal', 'Anomaly'], zero_division=0))
        
        # Calculate metrics for CSV summary
        tn, fp, fn, tp = confusion_matrix(subset['Actual'], subset['Predicted'], labels=[0,1]).ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = f1_score(subset['Actual'], subset['Predicted'], zero_division=0)
        
        # --- FIXED: Added 'FN' and 'TN' ---
        pairwise_results.append({
            'Pair': pair, 
            'Recall': recall, 
            'F1': f1, 
            'TP': tp, 
            'FP': fp, 
            'FN': fn,  # <--- This fixes the error
            'TN': tn
        })
        # 2. Stress Type Analysis
        print(f"    --- Breakdown by Stress Type for {pair} ---")
        
        for val, name in stress_map.items():
            # Mask rows where THIS pair had THIS specific stress type active
            type_mask = (subset['label_cu_stress_type'] == val) | (subset['label_du_stress_type'] == val)
            total_stress_samples = type_mask.sum()
            
            if total_stress_samples > 0:
                detected = subset.loc[type_mask, 'Predicted'].sum()
                type_recall = detected / total_stress_samples
                print(f"      > {name} Stress: Recall={type_recall:.4f} ({detected}/{total_stress_samples})")
            else:
                print(f"      > {name} Stress: No samples found")
    
    # Save detailed results
    df_analysis.to_csv("JVGAN_Detailed_Analysis.csv", index=False)
    pairwise_df = pd.DataFrame(pairwise_results)
    pairwise_df.to_csv("JVGAN_Pairwise_Results.csv", index=False)
    
    # ===============================
    # COMPREHENSIVE PER-PAIR & PER-FAULT ANALYSIS
    # ===============================
    analysis_results = run_comprehensive_analysis(df_analysis, model_name="JVGAN")
    
    # ===============================
    # 7. Visualization
    # ===============================
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    # MSE Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Validation MSE Distribution
    axes[0].hist(train_val_mse, bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[0].axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
    axes[0].set_xlabel('MSE')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Validation Set MSE Distribution (Normal Samples)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Test MSE Distribution
    axes[1].hist(test_mse[y_test_seq == 0], bins=50, alpha=0.7, color='green', label='Normal', edgecolor='black')
    axes[1].hist(test_mse[y_test_seq > 0], bins=50, alpha=0.7, color='red', label='Anomaly', edgecolor='black')
    axes[1].axvline(threshold, color='black', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
    axes[1].set_xlabel('MSE')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Test Set MSE Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("JVGAN_MSE_Distributions.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("MSE distribution plot saved as 'JVGAN_MSE_Distributions.png'")
    
    # Pairwise Performance Comparison
    if len(pairwise_df) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Recall comparison
        axes[0].bar(pairwise_df['Pair'], pairwise_df['Recall'], color='steelblue', edgecolor='black')
        axes[0].axhline(0.5, color='red', linestyle='--', alpha=0.5)
        axes[0].set_ylabel('Recall')
        axes[0].set_title('Detection Recall by Pair')
        axes[0].set_ylim(0, 1.1)
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # F1 Score comparison
        axes[1].bar(pairwise_df['Pair'], pairwise_df['F1'], color='coral', edgecolor='black')
        axes[1].set_ylabel('F1 Score')
        axes[1].set_title('F1 Score by Pair')
        axes[1].set_ylim(0, 1.1)
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig("JVGAN_Pairwise_Performance.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("Pairwise performance plot saved as 'JVGAN_Pairwise_Performance.png'")
    # MSE Timeline per Pair
    unique_pairs = np.unique(test_seq_pairs)
    fig, axes = plt.subplots(len(unique_pairs), 1, figsize=(15, 4*len(unique_pairs)))
    if len(unique_pairs) == 1:
        axes = [axes]
    
    for i, pair in enumerate(unique_pairs):
        mask = (test_seq_pairs == pair)
        pair_mse = test_mse[mask]
        pair_true = y_test_seq[mask]
        
        axes[i].plot(pair_mse, label='MSE', color='blue', alpha=0.7, linewidth=1)
        axes[i].axhline(threshold, color='red', linestyle='--', label=f'Threshold: {threshold:.4f}', linewidth=2)
        axes[i].scatter(np.where(pair_true > 0)[0], pair_mse[pair_true > 0], 
                    color='red', s=50, label='True Anomalies', zorder=5)
        axes[i].set_ylabel('MSE (Reconstruction Error)')
        axes[i].set_title(f'Anomaly Detection Timeline - Pair: {pair}')
        axes[i].legend(loc='upper right')
        axes[i].grid(True, alpha=0.3)
    
    plt.xlabel('Time Index')
    plt.tight_layout()
    plt.savefig("JVGAN_MSE_Timeline.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("MSE timeline plot saved as 'JVGAN_MSE_Timeline.png'")
    
    # ===============================
    # 8. Final Summary Report
    # ===============================
    print("\n" + "="*60)
    print("FINAL SUMMARY REPORT")
    print("="*60)
    print("\nModel Configuration:")
    print(f"  Time Steps: {TIME_STEPS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Threshold Percentile: {THRESHOLD_PERC}")
    print(f"  Device: {DEVICE}")
    
    print("\nGlobal Results:")
    tn, fp, fn, tp = confusion_matrix(y_test_seq, y_pred).ravel()
    print(f"  True Positives: {tp}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")
    print(f"  True Negatives: {tn}")
    print(f"  Recall (Sensitivity): {tp/(tp+fn):.4f}")
    print(f"  Specificity: {tn/(tn+fp):.4f}")
    print(f"  Precision: {tp/(tp+fp) if (tp+fp) > 0 else 0:.4f}")
    print(f"  F1 Score: {f1_score(y_test_seq, y_pred, zero_division=0):.4f}")
    
    print("\nPairwise Performance:")
    for idx, row in pairwise_df.iterrows():
        print(f"  {row['Pair']}: Recall={row['Recall']:.4f}, F1={row['F1']:.4f}, TP={int(row['TP'])}, FP={int(row['FP'])}, FN={int(row['FN'])}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE - PAIRWISE JOINT VAE")
    print("="*60)
    print("\nGenerated Files:")
    print("  - JVGAN_Training_Loss.png")
    print("  - JVGAN_CM_Pairwise.png")
    print("  - JVGAN_MSE_Distributions.png")
    print("  - JVGAN_Pairwise_Performance.png")
    print("  - JVGAN_MSE_Timeline.png")
    print("  - JVGAN_Pairwise_Results.csv")

if __name__ == "__main__":
    main()
