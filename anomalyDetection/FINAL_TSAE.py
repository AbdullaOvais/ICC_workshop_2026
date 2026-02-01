import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
import warnings
from typing import List, Tuple, Optional, Dict

from models.efficient_TSAE import EfficientTSAE, DepthwiseSeparableConv, ChannelAttention, MultiScaleTemporalBlock

warnings.filterwarnings('ignore')

from scripts.analysis_utils import run_comprehensive_analysis

# ===============================
# 1. Hardware Configuration
# ===============================
if torch.cuda.is_available():
    DEVICE = "cuda"
    gpu_count = torch.cuda.device_count()
    print(f"✅ GPU Detected: {torch.cuda.get_device_name(0)}")
    torch.backends.cudnn.benchmark = True
else:
    DEVICE = "cpu"
    print("⚠️ No GPU detected. Running on CPU.")

# ===============================
# Load Environment Variables & Config
# ===============================
load_dotenv()
TIME_STEPS = int(os.getenv('Context_TIME_STEP', 10))
BATCH_SIZE = int(os.getenv('Context_BATCH_SIZE', 64)) 
THRESHOLD_PERC = float(os.getenv('Context_Perc', 99.9)) # 99th percentile usually better for AE
NUM_EPOCHS = int(os.getenv('Context_NUM_EPOCHS', 100))
EARLY_STOPPING_PATIENCE = int(os.getenv('Context_EARLY_STOPPING_PATIENCE', 20))

# Reduce batch size for 2D CNN if memory is tight
if BATCH_SIZE > 64:
    BATCH_SIZE = 64

print(f"Configuration loaded:")
print(f"  TIME_STEPS: {TIME_STEPS}")
print(f"  BATCH_SIZE: {BATCH_SIZE}")
print(f"  DEVICE: {DEVICE}")

# ===============================
# Reproducibility
# ===============================
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

# ===============================
# Configuration - File Paths
# ===============================
RAW_TRAIN_FILE = "dataset/normal_3cu4_4du4.csv"
RAW_TEST_FILE = "dataset/test_3cu4_4du4_actual.csv"

PAIRS = [
    {'cu': 'srscu0', 'du': 'srsdu0', 'pci': 'PCI-1'},
    {'cu': 'srscu0', 'du': 'srsdu1', 'pci': 'PCI-2'},
    {'cu': 'srscu1', 'du': 'srsdu2', 'pci': 'PCI-3'}
]
ALL_DUS = ['srsdu0', 'srsdu1', 'srsdu2']
ALL_PCIS = ['PCI-1', 'PCI-2', 'PCI-3']
LABEL_COLS = ['label_cu_stress', 'label_du_stress', 'label_cu_stress_type', 'label_du_stress_type']

# ===============================
# 2. Data Preprocessing (YOUR EXACT PIPELINE)
# ===============================
def get_metric_suffix(col_name, pattern):
    return col_name.split(pattern)[-1].strip('_')

def transform_to_pairwise(raw_df):
    columns = raw_df.columns.tolist()
    node_cols = [c for c in columns if "node_" in c or "process_" in c]
    long_format_rows = []
    
    for idx, raw_row in raw_df.iterrows():
        if idx % 5000 == 0:
            print(f"  Processing row {idx}/{len(raw_df)}...")
        
        for pair in PAIRS:
            new_row = {
                'Timestamp': raw_row.get('Timestamp', idx),
                'pair_id': f"{pair['cu']}_{pair['du']}"
            }
            
            # Extract metrics
            cu_pod_cols = [c for c in columns if pair['cu'] in c]
            for c in cu_pod_cols:
                if c in raw_row.index: new_row[f"cu_cadvisor_{get_metric_suffix(c, pair['cu'])}"] = raw_row[c]
            for c in node_cols:
                if c in raw_row.index: new_row[f"cu_node_{c}"] = raw_row[c]
            
            du_pod_cols = [c for c in columns if pair['du'] in c]
            for c in du_pod_cols:
                if c in raw_row.index: new_row[f"du_cadvisor_{get_metric_suffix(c, pair['du'])}"] = raw_row[c]
            pci_cols = [c for c in columns if pair['pci'] in c]
            for c in pci_cols:
                if c in raw_row.index: new_row[f"du_ms_{get_metric_suffix(c, pair['pci'])}"] = raw_row[c]
            for c in node_cols:
                if c in raw_row.index: new_row[f"du_node_{c}"] = raw_row[c]
            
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
            
            for c in node_cols:
                if c in raw_row.index: new_row[f"other_avg_node_{c}"] = raw_row[c]
            
            # Labels
            new_row['label_cu_stress_type'] = raw_row.get(f"{pair['cu']}_stressType", 0)
            new_row['label_du_stress_type'] = raw_row.get(f"{pair['du']}_stressType", 0)
            new_row['label_cu_stress'] = raw_row.get(f"{pair['cu']}_stepStress", 0) if f"{pair['cu']}_stepStress" in raw_row.index else 0
            new_row['label_du_stress'] = raw_row.get(f"{pair['du']}_stepStress", 0) if f"{pair['du']}_stepStress" in raw_row.index else 0
            
            long_format_rows.append(new_row)
    
    return pd.DataFrame(long_format_rows).fillna(0)

def load_and_preprocess(file_path, is_raw=True):
    print(f"Loading data from {file_path}...")
    try:
        raw_df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
        exit(1)

    if is_raw:
        print("Transforming to pairwise format...")
        df = transform_to_pairwise(raw_df)
    else:
        df = raw_df
    
    is_fault = ((df['label_cu_stress'] > 0) | (df['label_du_stress'] > 0)).astype(int)
    
    meta_cols = ['Timestamp', 'pair_id'] + LABEL_COLS
    available_cols = [c for c in meta_cols if c in df.columns]
    metadata = df[available_cols].copy()
    pair_ids = df['pair_id']
    
    X = df.drop(columns=LABEL_COLS + ["Timestamp", "pair_id"], errors="ignore")
    X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    X = X.diff().fillna(0).clip(lower=0) 
    
    return X, is_fault, metadata, pair_ids

def create_group_aware_sequences(data, labels, pair_ids, time_steps):
    X_seq, y_lab, pair_seq = [], [], []
    for pair in pair_ids.unique():
        mask = (pair_ids == pair)
        pair_data = data[mask].reset_index(drop=True)
        pair_labels = labels[mask].reset_index(drop=True).values
        
        if len(pair_data) > time_steps:
            for i in range(len(pair_data) - time_steps):
                X_seq.append(pair_data.iloc[i : i + time_steps].values)
                y_lab.append(pair_labels[i + time_steps - 1])
                pair_seq.append(pair)
                
    return np.array(X_seq), np.array(y_lab), np.array(pair_seq)

# ===============================
# MAIN EXECUTION FUNCTION
# ===============================
def main():
    # --- LOAD DATA ---
    print("\n" + "="*60)
    print("LOADING DATA")
    print("="*60)
    X_train_raw, y_train, train_meta, train_pairs = load_and_preprocess(RAW_TRAIN_FILE, is_raw=True)
    X_test_raw, y_test, test_meta, test_pairs = load_and_preprocess(RAW_TEST_FILE, is_raw=True)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X_train_raw.columns)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_test_raw.columns)
    X_train_scaled_df['pair_id'] = train_pairs.values
    X_test_scaled_df['pair_id'] = test_pairs.values
    
    print(f"\nCreating sequences (TIME_STEPS={TIME_STEPS})...")
    X_train_seq, y_train_seq, train_seq_pairs = create_group_aware_sequences(
        X_train_scaled_df.drop(columns=['pair_id']), y_train, train_pairs, TIME_STEPS
    )
    X_test_seq, y_test_seq, test_seq_pairs = create_group_aware_sequences(
        X_test_scaled_df.drop(columns=['pair_id']), y_test, test_pairs, TIME_STEPS
    )
    
    # Filter Normal & Sequential Split
    normal_mask = (y_train_seq == 0)
    X_train_normal = X_train_seq[normal_mask]
    
    split_idx = int(len(X_train_normal) * 0.8)
    X_train_train = X_train_normal[:split_idx]
    X_train_val = X_train_normal[split_idx:]
    
    print(f"Train Normal sequences: {X_train_train.shape}")
    print(f"Val Normal sequences: {X_train_val.shape}")
    
    # Create Tensors
    X_train_train_tensor = torch.tensor(X_train_train, dtype=torch.float32)
    X_train_val_tensor = torch.tensor(X_train_val, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32)
    
    # ===============================
    # 4. Initialize Model
    # ===============================
    print("\n" + "="*60)
    print("INITIALIZING EfficientTSAE")
    print("="*60)
    input_dim = X_train_raw.shape[1]
    print(f"Input Shape: [Batch, Time={TIME_STEPS}, Feat={input_dim}]")
    
    # Model expects image-like input: (B, Channels=1, Height=Time, Width=Feat)
    model = EfficientTSAE(
        in_channels=1, 
        height=TIME_STEPS, 
        width=input_dim, 
        latent_dim=64,
        use_variational=False # Set to True if you want VAE behavior
    ).to(DEVICE)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # ===============================
    # 5. Training Loop
    # ===============================
    print("\n" + "="*60)
    print(f"TRAINING ON {DEVICE}")
    print("="*60)
    
    # Check if model already exists
    checkpoint_dir = "checkpoints_tsae"
    best_model_path = os.path.join(checkpoint_dir, "best_tsae.pt")
    
    if os.path.exists(best_model_path):
        print(f"Loading existing TSAE model from {best_model_path}")
        model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
        print("Model loaded successfully. Skipping training.")
    else:
        print(f"TSAE model not found at {best_model_path}. Training new model...")
    
        loader = DataLoader(
            TensorDataset(X_train_train_tensor), 
            batch_size=BATCH_SIZE, 
            shuffle=True,
            num_workers=4, 
            pin_memory=True if DEVICE == 'cuda' else False
        )
    
        train_losses = []
        best_val_loss = float('inf')
        early_stop_counter = 0
        os.makedirs(checkpoint_dir, exist_ok=True)
    
        # Pre-move validation data to GPU and RESHAPE
        X_train_val_gpu = X_train_val_tensor.unsqueeze(1).to(DEVICE) # (B, 1, T, F)
    
        for epoch in range(NUM_EPOCHS):
            model.train()
            epoch_loss = 0
            
            for (batch,) in loader:
                # Reshape: (B, T, F) -> (B, 1, T, F)
                x_img = batch.unsqueeze(1).to(DEVICE)
                
                optimizer.zero_grad()
                
                # Forward
                recon = model(x_img)
                
                # Loss: Compare reconstruction to original input
                loss = criterion(recon, x_img)
                
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_epoch_loss = epoch_loss / len(loader)
            train_losses.append(avg_epoch_loss)
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_recon = model(X_train_val_gpu)
                val_loss = criterion(val_recon, X_train_val_gpu).item()
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                early_stop_counter = 0
                torch.save(model.state_dict(), best_model_path)
            else:
                early_stop_counter += 1
            
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Train Loss: {avg_epoch_loss:.6f}, Val Loss: {val_loss:.6f}")
            
            if early_stop_counter >= EARLY_STOPPING_PATIENCE:
                print("Early stopping triggered")
                break
        
        print(f"\nTraining completed. Best Val Loss: {best_val_loss:.6f}")
    
        # Plot Loss
        plt.figure(figsize=(10, 5))
        plt.plot(train_losses, label='Training Loss')
        plt.title('EfficientTSAE Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.legend()
        plt.savefig("EfficientTSAE_Training_Loss.png") 
        plt.close()
    
    # ===============================
    # 6. Inference & Thresholding
    # ===============================
    print("\n" + "="*60)
    print("INFERENCE")
    print("="*60)
    
    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    model.eval()
    
    # Move Test Data to GPU and RESHAPE
    X_test_gpu = X_test_tensor.unsqueeze(1).to(DEVICE)
    
    with torch.no_grad():
        # 1. Validation Scores (for Threshold)
        val_recon = model(X_train_val_gpu)
        # MSE per sample (mean over C, H, W)
        train_val_mse = torch.mean((val_recon - X_train_val_gpu)**2, dim=(1, 2, 3)).cpu().numpy()
        
        # 2. Test Scores
        test_recon = model(X_test_gpu)
        test_mse = torch.mean((test_recon - X_test_gpu)**2, dim=(1, 2, 3)).cpu().numpy()
    
    print(f"Val MSE Mean: {train_val_mse.mean():.6f}")
    print(f"Test MSE Mean: {test_mse.mean():.6f}")
    
    threshold = np.percentile(train_val_mse, THRESHOLD_PERC)
    print(f"Threshold (Percentile {THRESHOLD_PERC}): {threshold:.6f}")
    
    y_pred = (test_mse > threshold).astype(int)
    
    # ===============================
    # 7. Reporting
    # ===============================
    print("\n" + "="*60)
    print("GLOBAL CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_test_seq, y_pred, target_names=['Normal', 'Anomaly']))
    
    cm = confusion_matrix(y_test_seq, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Anomaly'], yticklabels=['Normal', 'Anomaly'])
    plt.title(f"Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig("EfficientTSAE_CM.png") 
    plt.close()
    
    # ===============================
    # 8. Pairwise Analysis
    # ===============================
    aligned_meta_list = []
    for pair in test_pairs.unique():
        mask = (test_pairs == pair)
        p_meta = test_meta[mask]
        if len(p_meta) > TIME_STEPS:
            sliced_meta = p_meta.iloc[TIME_STEPS-1 : -1].copy()
            aligned_meta_list.append(sliced_meta)
    
    df_analysis = pd.concat(aligned_meta_list).reset_index(drop=True)
    
    if len(df_analysis) != len(y_pred):
        min_len = min(len(df_analysis), len(y_pred))
        df_analysis = df_analysis.iloc[:min_len]
        y_pred = y_pred[:min_len]
        y_test_seq = y_test_seq[:min_len]
        test_mse = test_mse[:min_len]
    
    df_analysis['Actual'] = y_test_seq
    df_analysis['Predicted'] = y_pred
    df_analysis['MSE'] = test_mse
    
    pairwise_results = []
    stress_map = {1: 'CPU', 2: 'Memory', 3: 'Network'}
    
    for pair in df_analysis['pair_id'].unique():
        subset = df_analysis[df_analysis['pair_id'] == pair]
        print(f"\n>>> Pair: {pair} (Samples: {len(subset)})")
        
        cm_pair = confusion_matrix(subset['Actual'], subset['Predicted'], labels=[0,1])
        tn, fp, fn, tp = cm_pair.ravel()
        
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = f1_score(subset['Actual'], subset['Predicted'], zero_division=0)
        pairwise_results.append({'Pair': pair, 'Recall': recall, 'F1': f1, 'TP': tp, 'FP': fp})
        
        print(classification_report(subset['Actual'], subset['Predicted'], target_names=['Normal', 'Anomaly'], zero_division=0))
        
        for val, name in stress_map.items():
            type_mask = (subset['label_cu_stress_type'] == val) | (subset['label_du_stress_type'] == val)
            if type_mask.sum() > 0:
                detected = subset.loc[type_mask, 'Predicted'].sum()
                print(f"      > {name}: Recall={detected/type_mask.sum():.4f} ({detected}/{type_mask.sum()})")
    
    df_analysis.to_csv("EfficientTSAE_Detailed_Analysis.csv", index=False)
    pd.DataFrame(pairwise_results).to_csv("EfficientTSAE_Pairwise_Results.csv", index=False)
    
    # ===============================
    # COMPREHENSIVE PER-PAIR & PER-FAULT ANALYSIS
    # ===============================
    analysis_results = run_comprehensive_analysis(df_analysis, model_name="EfficientTSAE")

if __name__ == "__main__":
    main()    
    print("\nDone. Results saved to CSVs.")