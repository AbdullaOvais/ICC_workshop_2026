import os

os.environ['OMP_NUM_THREADS'] = '32'
os.environ['MKL_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd
import torch
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from dotenv import load_dotenv
import yaml

from models.expert_Context_AE import ExpertLSTMAutoEncoder
from models.CUSTOM_CSDI import LoRACSDI
from scripts.analysis_utils import run_comprehensive_analysis



# ===============================
# ENV & CONFIG
# ===============================
load_dotenv()

TIME_STEPS = int(os.getenv("Context_TIME_STEP", 10))
DEVICE_STR = os.getenv("Context_DEVICE", "cuda")
DEVICE = DEVICE_STR if torch.cuda.is_available() else "cpu"

RAW_TRAIN_FILE = "dataset/normal_3cu4_4du4.csv"
RAW_TEST_FILE  = "dataset/icc_test_3cu4_4du4_udp_random.csv"

CHECKPOINT_PATH = "checkpoints/Expert_Context_AE_best_model.pt"
CSDI_CHECKPOINT_DIR = "checkpoints/CSDI"
CSDI_CONFIG_PATH = "custom_csdi_config.yaml"

PAIRS = [
    {"cu": "srscu0", "du": "srsdu0", "pci": "PCI-1"},
    {"cu": "srscu0", "du": "srsdu1", "pci": "PCI-2"},
    {"cu": "srscu1", "du": "srsdu2", "pci": "PCI-3"},
]

ALL_DUS = ["srsdu0", "srsdu1", "srsdu2"]
ALL_PCIS = ["PCI-1", "PCI-2", "PCI-3"]

LABEL_COLS = [
    "label_cu_stress",
    "label_du_stress",
    "label_cu_stress_type",
    "label_du_stress_type",
]

print("Using device:", DEVICE)

# ===============================
# UTILS
# ===============================
print("Initializing utility functions...")

def get_metric_suffix(col, pattern):
    return col.split(pattern)[-1].strip("_")

def load_csdi_config():
    """Load CSDI configuration with base config merge"""
    config_path = CSDI_CONFIG_PATH
    if not os.path.exists(config_path):
        config_path = os.path.join(os.path.dirname(__file__), "custom_csdi_config.yaml")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Merge with base CSDI config (same as training script)
    from models.CUSTOM_CSDI import load_config
    base_config = load_config()
    
    # Update base config with custom settings
    if 'train' in config:
        base_config['train'].update(config['train'])
    if 'diffusion' in config:
        base_config['diffusion'].update(config['diffusion'])
    if 'model' in config:
        base_config['model'].update(config['model'])
    if 'lora' in config:
        base_config['lora'] = config['lora']
    if 'missing_ranges' in config:
        base_config['missing_ranges'] = config['missing_ranges']
    if 'anomaly_detection' in config:
        base_config['anomaly_detection'] = config['anomaly_detection']
    
    # Add target_dim from data section if not in model
    if 'data' in config and 'target_dim' in config['data']:
        base_config['target_dim'] = config['data']['target_dim']
    
    return base_config

def select_lora_adapter(missing_ratio, config):
    """Select LoRA adapter based on missing ratio"""
    missing_ranges = config['missing_ranges']
    for i, (min_r, max_r) in enumerate(missing_ranges):
        if min_r <= missing_ratio < max_r:
            return f"lora_{min_r:.1f}_{max_r:.1f}.pth"
    # If not found, use the last one
    return f"lora_{missing_ranges[-1][0]:.1f}_{missing_ranges[-1][1]:.1f}.pth"

def get_metric_suffix(col, pattern):
    return col.split(pattern)[-1].strip("_")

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
            # Inside transform_to_pairwise, under --- D. LABELS & STRESS ---
            cu_stress_type = raw_row.get(f"{pair['cu']}_stressType", 0)
            du_stress_type = raw_row.get(f"{pair['du']}_stressType", 0)
            new_row['label_cu_stress_type'] = cu_stress_type
            new_row['label_du_stress_type'] = du_stress_type
            cu_stress = raw_row.get(f"{pair['cu']}_stepStress", 0) if f"{pair['cu']}_stepStress" in raw_row.index else 0
            du_stress = raw_row.get(f"{pair['du']}_stepStress", 0) if f"{pair['du']}_stepStress" in raw_row.index else 0
            new_row['label_cu_stress'] = cu_stress
            new_row['label_du_stress'] = du_stress
            
            long_format_rows.append(new_row)
    
    result_df = pd.DataFrame(long_format_rows)
    result_df = result_df.fillna(0)
    return result_df

# ===============================
# LOAD & PREPROCESS
# ===============================
print("Defining data loading and preprocessing functions...")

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

def load_and_preprocess(path):
    print(f"Loading data from {path}...")
    raw = pd.read_csv(path)
    
    df = transform_to_pairwise(raw)
    
    # Anomaly is true if either CU or DU stress is active
    y = ((df['label_cu_stress'] > 0) | (df['label_du_stress'] > 0)).astype(int)
    
    # Metadata for pairwise tracking (include stress types for analysis)
    if 'Timestamp' in df.columns:
        meta = df[['Timestamp', 'pair_id', 'label_cu_stress_type', 'label_du_stress_type']].copy()
    else:
        meta = df[['pair_id', 'label_cu_stress_type', 'label_du_stress_type']].copy()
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
    
    print(f"Preprocessing complete: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Positive labels: {y.sum()}, Negative labels: {len(y) - y.sum()}")

    return X, y, meta, pair_ids

# ===============================
# SEQUENCE CREATION
# ===============================
print("Defining sequence creation function...")

def create_sequences(X, y, pair_ids):
    """
    Create sequences ensuring they don't cross between different CU-DU pairs.
    CRITICAL: Each window is created ONLY from data within a single pair.
    Windows from pair A will NEVER mix with data from pairs B or C.
    This maintains data integrity for pairwise anomaly detection.
    """
    X_seq, y_lab, p_seq = [], [], []
    unique_pairs = pair_ids.unique()
    
    # Process each CU-DU pair independently
    for pair in unique_pairs:
        mask = (pair_ids == pair)
        pair_data = X[mask].reset_index(drop=True)  # Get ONLY this pair's data
        pair_labels = y[mask].reset_index(drop=True).values  # Get ONLY this pair's labels
        
        # Only create sequences if we have enough data points for this pair
        if len(pair_data) > TIME_STEPS:
            # Create sliding windows WITHIN this pair only
            for i in range(len(pair_data) - TIME_STEPS):
                X_seq.append(pair_data.iloc[i : i + TIME_STEPS].values)
                y_lab.append(pair_labels[i + TIME_STEPS - 1])
                p_seq.append(pair)
                
    return np.array(X_seq), np.array(y_lab), np.array(p_seq)


def main():
    print("="*60)
    print("STARTING EXPERT AE + MC DROPOUT + CSDI LoRA PIPELINE")
    print("="*60)

    # ===============================
    # LOAD CSDI CONFIG
    # ===============================
    print("\n1. LOADING CSDI CONFIGURATION")
    print("-" * 40)
    csdi_config = load_csdi_config()
    IMPUTE_THRESHOLD = csdi_config['anomaly_detection']['threshold']
    print(f"Loaded CSDI config from {CSDI_CONFIG_PATH}")
    print(f"Impute threshold: {IMPUTE_THRESHOLD}")
    print(f"CSDI expected dimensions from config:")
    print(f"  - seq_length: {csdi_config.get('data', {}).get('seq_length', 'unknown')}")
    print(f"  - side_dim: {csdi_config.get('diffusion', {}).get('side_dim', 'unknown')}")
    print(f"  - target_dim (features): {csdi_config.get('model', {}).get('target_dim', csdi_config.get('data', {}).get('target_dim', 'unknown'))}")

    # ===============================
    # LOAD DATA
    # ===============================
    print("\n2. LOADING AND PREPROCESSING DATA")
    print("-" * 40)

    print(f"Loading training data from: {RAW_TRAIN_FILE}")
    X_train_raw, y_train, train_meta, train_pairs = load_and_preprocess(RAW_TRAIN_FILE)

    print(f"Loading test data from: {RAW_TEST_FILE}")
    X_test_raw,  y_test,  test_meta,  test_pairs  = load_and_preprocess(RAW_TEST_FILE)

    print("\nApplying StandardScaler...")
    scaler = StandardScaler()
    X_train_raw = scaler.fit_transform(X_train_raw)
    X_test_raw  = scaler.transform(X_test_raw)
    print("Feature scaling complete.")

    print("\nCreating sequences...")
    X_train_seq, y_train_seq, _ = create_sequences(
        pd.DataFrame(X_train_raw), y_train, train_pairs
    )
    X_test_seq, y_test_seq, test_seq_pairs = create_sequences(
        pd.DataFrame(X_test_raw), y_test, test_pairs
    )

    print(f"Training sequences: {X_train_seq.shape}, Test sequences: {X_test_seq.shape}")

    # Normal-only for training
    X_train_normal = X_train_seq[y_train_seq == 0]
    print(f"Using {len(X_train_normal)} normal sequences for training")

    # ===============================
    # LOAD AE MODEL
    # ===============================
    print("\n3. LOADING AUTOENCODER MODEL")
    print("-" * 40)

    def train_ae_model(model, X_train, X_val, epochs=200, patience=5, lr=1e-3):
        """
        Train AE model with early stopping, best model checkpointing, and adaptive learning rate
        """
        import torch.optim as optim
        from torch.optim.lr_scheduler import ReduceLROnPlateau

        print(f"Setting up optimizer and scheduler (lr={lr}, patience={patience})...")
        optimizer = optim.Adam(model.parameters(), lr=lr)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=patience//2)

        best_loss = float('inf')
        epochs_no_improve = 0
        best_model_path = CHECKPOINT_PATH

        print(f"Training AE model for {epochs} epochs with early stopping (patience={patience})...")

        for epoch in range(epochs):
            model.train()
            epoch_loss = 0

            # Training step
            optimizer.zero_grad()
            output = model(X_train)
            loss = torch.mean((X_train - output) ** 2)
            loss.backward()
            optimizer.step()

            epoch_loss = loss.item()

            # Validation
            model.eval()
            with torch.no_grad():
                val_output = model(X_val)
                val_loss = torch.mean((X_val - val_output) ** 2).item()

            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {epoch_loss:.6f}, Val Loss: {val_loss:.6f}")

            # Check for improvement
            if val_loss < best_loss - 1e-4:  # min_delta
                best_loss = val_loss
                epochs_no_improve = 0
                # Save best model
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'epoch': epoch,
                    'loss': best_loss
                }, best_model_path)
                print(f"✓ New best model saved (loss: {best_loss:.6f})")
            else:
                epochs_no_improve += 1
                print(f"No improvement for {epochs_no_improve} epoch(s)")

            # Learning rate scheduling
            scheduler.step(val_loss)

            # Early stopping
            if epochs_no_improve >= patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                print(f"Best validation loss: {best_loss:.6f}")
                break

        # Load best model
        checkpoint = torch.load(best_model_path, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded best model from epoch {checkpoint.get('epoch', 'unknown')}")

        return model

    print(f"Initializing ExpertLSTMAutoEncoder model...")
    model = ExpertLSTMAutoEncoder(TIME_STEPS, X_train_seq.shape[2]).to(DEVICE)

    if os.path.exists(CHECKPOINT_PATH):
        print(f"Loading existing AE model from {CHECKPOINT_PATH}")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        print("Existing model loaded successfully.")
    else:
        print(f"AE model not found at {CHECKPOINT_PATH}. Training new model...")

        # Prepare training data
        X_train_tensor = torch.tensor(X_train_normal, dtype=torch.float32).to(DEVICE)
        print(f"Training data tensor shape: {X_train_tensor.shape}")

        # Create validation set (10% of training data)
        val_size = max(1, len(X_train_tensor) // 10)
        X_train_split = X_train_tensor[:-val_size]
        X_val_split = X_train_tensor[-val_size:]

        print(f"Training split: {X_train_split.shape}, Validation split: {X_val_split.shape}")

        # Train model
        model = train_ae_model(
            model=model,
            X_train=X_train_split,
            X_val=X_val_split,
            epochs=200,  # Can be high, early stopping will handle
            patience=5,
            lr=1e-3
        )

    model.eval()
    print("Model set to evaluation mode.")

    X_train_tensor = torch.tensor(X_train_normal, dtype=torch.float32).to(DEVICE)
    X_test_tensor  = torch.tensor(X_test_seq, dtype=torch.float32).to(DEVICE)
    print(f"Test tensor shape: {X_test_tensor.shape}")

    # ===============================
    # AE RECON ERROR (FP FILTER)
    # ===============================
    print("\n5. COMPUTING AE RECONSTRUCTION ERRORS")
    print("-" * 40)

    def recon_error(model, x, bs=128):
        print(f"Computing reconstruction errors for {len(x)} samples (batch_size={bs})...")
        errs = []
        with torch.no_grad():
            for i in range(0, len(x), bs):
                b = x[i:i+bs]
                r = model(b)
                e = torch.mean((b - r) ** 2, dim=(1,2))
                errs.append(e.cpu())
        result = torch.cat(errs).numpy()
        print(f"Reconstruction error computation complete. Shape: {result.shape}")
        return result

    print("Computing training set reconstruction errors...")
    ae_train_err = recon_error(model, X_train_tensor)

    print("Computing test set reconstruction errors...")
    ae_test_err  = recon_error(model, X_test_tensor)

    AE_THRESHOLD = np.percentile(ae_train_err, 99.9)
    y_pred_ae = (ae_test_err > AE_THRESHOLD).astype(int)

    print(".4f")
    print(f"AE predictions: {y_pred_ae.sum()} anomalies detected")

    # ===============================
    # LOAD CSDI MODELS
    # ===============================
    print("\n5. LOADING CSDI MODELS")
    print("-" * 40)

    print("Loading base CSDI model...")
    base_model_path = os.path.join(CSDI_CHECKPOINT_DIR, "base_model.pth")
    
    # Check if saved training config exists and use its dimensions
    saved_config_path = os.path.join(CSDI_CHECKPOINT_DIR, "training_config.yaml")
    model_config = csdi_config
    if os.path.exists(saved_config_path):
        with open(saved_config_path, 'r') as f:
            saved_config = yaml.safe_load(f)
        print(f"Using saved model dimensions: target_dim={saved_config.get('target_dim', 'unknown')}")
        # Use saved config for model dimensions, but current config for other settings
        model_config = csdi_config.copy()
        model_config['target_dim'] = saved_config.get('target_dim', csdi_config['target_dim'])
    
    csdi_model = LoRACSDI(
        config=model_config,
        device=DEVICE,
        lora_r=csdi_config['lora']['r'],
        lora_alpha=csdi_config['lora']['alpha']
    )
    csdi_model.load_state_dict(torch.load(base_model_path, map_location=DEVICE))
    csdi_model.to(DEVICE)
    csdi_model.eval()
    
    # Validate model dimensions
    expected_features = X_test_seq.shape[2]  # n_features from data
    expected_seq_len = TIME_STEPS
    
    print(f"Model validation:")
    print(f"  - Expected features: {expected_features} (from data)")
    print(f"  - Expected sequence length: {expected_seq_len} (TIME_STEPS)")
    print(f"  - Model target_dim: {csdi_config.get('target_dim', 'unknown')}")
    print(f"  - Config seq_length: {csdi_config.get('data', {}).get('seq_length', 'unknown')}")
    
    # Check if saved training config exists and matches
    saved_config_path = os.path.join(CSDI_CHECKPOINT_DIR, "training_config.yaml")
    if os.path.exists(saved_config_path):
        with open(saved_config_path, 'r') as f:
            saved_config = yaml.safe_load(f)
        
        saved_target_dim = saved_config.get('target_dim', 'unknown')
        saved_seq_length = saved_config.get('data', {}).get('seq_length', 'unknown')
        
        print(f"  - Saved model target_dim: {saved_target_dim}")
        print(f"  - Saved model seq_length: {saved_seq_length}")
        
        if saved_target_dim != expected_features or saved_seq_length != expected_seq_len:
            print(f"WARNING: Saved model dimensions don't match current data!")
            print(f"  - Saved model: {saved_seq_length} seq_len, {saved_target_dim} features")
            print(f"  - Current data: {expected_seq_len} seq_len, {expected_features} features")
            print(f"  - Please retrain CSDI model with: python3 FINAL_CSDI_LoRA.py --data_path {RAW_TEST_FILE}")
    
    print("Base CSDI model loaded.")

    # ===============================
    # MC DROPOUT + CSDI IMPUTATION
    # ===============================
    print("\n6. APPLYING MC DROPOUT + CSDI IMPUTATION")
    print("-" * 40)

    print("Running MC Dropout for flagged anomalies...")
    y_pred_final = y_pred_ae.copy()

    # Get indices of initially flagged anomalies
    anomaly_indices = np.where(y_pred_ae == 1)[0]
    print(f"Processing {len(anomaly_indices)} initially flagged anomalies...")

    # Check if CSDI model dimensions are compatible
    csdi_compatible = False
    try:
        # Test CSDI compatibility with a small sample
        test_sequence = X_test_seq[0]  # Shape: (TIME_STEPS, n_features)
        test_seq_tensor = torch.tensor(test_sequence, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        test_mask = torch.ones_like(test_seq_tensor, dtype=torch.float32)

        print(f"DEBUG: CSDI Input dimensions:")
        print(f"  - test_seq_tensor.shape: {test_seq_tensor.shape}")
        print(f"  - test_mask.shape: {test_mask.shape}")
        print(f"  - TIME_STEPS: {TIME_STEPS}")
        print(f"  - n_features: {test_sequence.shape[1]}")

        # Try to get side info (permute mask to match CSDI expectations: B, K, L)
        test_side_info = csdi_model.get_side_info(
            torch.arange(TIME_STEPS).float().to(DEVICE),  # (TIME_STEPS,) instead of (1, TIME_STEPS)
            test_mask.permute(0, 2, 1)  # (1, TIME_STEPS, n_features) -> (1, n_features, TIME_STEPS)
        )
        print(f"  - side_info.shape: {test_side_info.shape}")
        csdi_compatible = True
        print("CSDI model dimensions are compatible.")
    except Exception as e:
        print(f"CSDI model dimension mismatch detected: {e}")
        print("Skipping CSDI imputation and using AE + MC Dropout only.")
        csdi_compatible = False

    if csdi_compatible:
        for idx in anomaly_indices:
            sequence = X_test_seq[idx]  # Shape: (TIME_STEPS, n_features)
            seq_tensor = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0).to(DEVICE)  # (1, TIME_STEPS, n_features)

            # MC Dropout: 100 samples using plain model with dropout enabled
            mc_reconstructions = []
            model.train()  # Enable dropout
            
            for _ in range(100):
                with torch.no_grad():
                    recon = model(seq_tensor)  # (1, TIME_STEPS, n_features)
                    mc_reconstructions.append(recon.cpu().numpy())
            
            model.eval()  # Restore eval mode
            mc_reconstructions = np.array(mc_reconstructions)  # (100, 1, TIME_STEPS, n_features)
            mc_reconstructions = mc_reconstructions.squeeze(1)  # (100, TIME_STEPS, n_features)

            # Create mask for values outside uncertainty bounds
            mask = np.zeros_like(sequence, dtype=bool)  # True where we mask

            for t in range(TIME_STEPS):
                for f in range(sequence.shape[1]):
                    original_val = sequence[t, f]
                    mc_vals = mc_reconstructions[:, t, f]
                    min_val = np.min(mc_vals)
                    max_val = np.max(mc_vals)

                    if original_val < min_val or original_val > max_val:
                        mask[t, f] = True

            # Calculate missing ratio
            missing_ratio = np.mean(mask)
            print(f"Sequence {idx}: missing_ratio = {missing_ratio:.3f}")

            if missing_ratio > 0:
                # Select appropriate LoRA adapter
                lora_adapter = select_lora_adapter(missing_ratio, csdi_config)
                lora_path = os.path.join(CSDI_CHECKPOINT_DIR, lora_adapter)

                if os.path.exists(lora_path):
                    print(f"Loading LoRA adapter: {lora_adapter}")
                    csdi_model.load_lora_weights(lora_path)
                else:
                    print(f"LoRA adapter {lora_adapter} not found, using base model only")

                # Prepare data for CSDI imputation
                observed_data = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0).to(DEVICE)  # (1, TIME_STEPS, n_features)
                cond_mask = torch.tensor(~mask, dtype=torch.float32).unsqueeze(0).to(DEVICE)  # (1, TIME_STEPS, n_features) - 1 where observed
                side_info = csdi_model.get_side_info(
                    torch.arange(TIME_STEPS).float().to(DEVICE),  # (TIME_STEPS,)
                    cond_mask.permute(0, 2, 1)  # (1, n_features, TIME_STEPS)
                )

                # Impute
                imputed_samples = csdi_model.base_model.impute(
                    observed_data.permute(0, 2, 1),  # (B, K, L) -> (1, n_features, TIME_STEPS)
                    cond_mask.permute(0, 2, 1),      # (1, n_features, TIME_STEPS)
                    side_info,
                    n_samples=1
                )  # (1, 1, n_features, TIME_STEPS)

                imputed_sequence = imputed_samples[0, 0].permute(1, 0).cpu().numpy()  # (TIME_STEPS, n_features)

                # Check if imputed values are close to original (within threshold)
                max_diff = np.max(np.abs(imputed_sequence - sequence))
                print(f"Sequence {idx}: max_diff = {max_diff:.4f}, threshold = {IMPUTE_THRESHOLD}")

                if max_diff <= IMPUTE_THRESHOLD:
                    y_pred_final[idx] = 0  # Not an anomaly
                    print(f"Sequence {idx}: Flagged as NOT anomaly after imputation")
                else:
                    print(f"Sequence {idx}: Remains anomaly")
            else:
                print(f"Sequence {idx}: No masking needed, remains anomaly")
    else:
        # CSDI not compatible, use Expert AE + MC Dropout only
        print("Using Expert AE + MC Dropout predictions without CSDI imputation.")
        # The predictions are already set to y_pred_ae

    final_anomalies = y_pred_final.sum()
    print(f"Final predictions after MC Dropout{' + CSDI' if csdi_compatible else ''}: {final_anomalies} anomalies detected")

    # ===============================
    # EVALUATION
    # ===============================
    print("\n7. EVALUATION AND RESULTS")
    print("-" * 40)

    print("Generating classification report...")
    model_name = "Expert AE + MC Dropout + CSDI LoRA" if csdi_compatible else "Expert AE + MC Dropout"
    print(f"\nFINAL REPORT ({model_name})")
    print(classification_report(y_test_seq, y_pred_final, digits=4))

    print("Computing confusion matrix...")
    cm = confusion_matrix(y_test_seq, y_pred_final)
    print("Confusion Matrix:\n", cm)

    # ===============================
    # SAVE RESULTS
    # ===============================
    print("\n8. SAVING RESULTS")
    print("-" * 40)

    print("Creating results DataFrame...")
    results = pd.DataFrame({
        "Actual": y_test_seq,
        "Predicted": y_pred_final,
        "AE_ReconError": ae_test_err
    })

    results_file = f"{'Expert_AE_CSDI_LoRA' if csdi_compatible else 'Expert_AE_MC_Dropout'}_Results.csv"
    results.to_csv(results_file, index=False)
    print(f"Results saved to {results_file}")

    # ===============================
    # METADATA ALIGNMENT
    # ===============================
    print("\n9. METADATA ALIGNMENT")
    print("-" * 40)

    print("Aligning metadata with predictions...")
    meta_rows = []
    for pair in test_pairs.unique():
        m = test_meta[test_pairs == pair]
        if len(m) > TIME_STEPS:
            meta_rows.append(m.iloc[TIME_STEPS-1:-1])

    df_meta = pd.concat(meta_rows).reset_index(drop=True)
    df_meta = df_meta.iloc[:len(results)]

    df_meta["Actual"] = y_test_seq[:len(df_meta)]
    df_meta["Predicted"] = y_pred_final[:len(df_meta)]

    meta_file = f"{'Expert_AE_CSDI_LoRA' if csdi_compatible else 'Expert_AE_MC_Dropout'}_Analysis.csv"
    df_meta.to_csv(meta_file, index=False)
    print(f"Detailed analysis saved to {meta_file}")

    # ===============================
    # COMPREHENSIVE ANALYSIS
    # ===============================
    print("\n10. COMPREHENSIVE ANALYSIS")
    print("-" * 40)

    print("Running comprehensive analysis...")
    analysis_model_name = "Expert_AE_CSDI_LoRA" if csdi_compatible else "Expert_AE_MC_Dropout"
    run_comprehensive_analysis(
        df_meta,
        model_name=analysis_model_name
    )
    print("Comprehensive analysis complete.")

    # ===============================
    # FINAL SUMMARY
    # ===============================
    print("\n" + "="*60)
    pipeline_name = "EXPERT AE + MC DROPOUT + CSDI LoRA" if csdi_compatible else "EXPERT AE + MC DROPOUT"
    print(f"PIPELINE COMPLETE: {pipeline_name}")
    print("="*60)
    print(f"Training data: {RAW_TRAIN_FILE}")
    print(f"Test data: {RAW_TEST_FILE}")
    print(f"Time steps: {TIME_STEPS}")
    print(f"Device: {DEVICE}")
    print(f"Initial anomalies (AE): {y_pred_ae.sum()}")
    print(f"Final anomalies (after MC Dropout{' + CSDI' if csdi_compatible else ''}): {final_anomalies}")
    if csdi_compatible:
        print(f"Impute threshold: {IMPUTE_THRESHOLD}")
    print(f"Results saved to: {results_file}")
    print(f"Detailed analysis: {meta_file}")
    print("="*60)
    
if __name__ == "__main__":
    main()


# PYTHONPATH=/home/whitedevil/workspace/WFH/ICC_workshop_2026/anomalyDetection/CSDI:$PYTHONPATH python FINAL_Raw_GMM_AE_Gating_CSDI_LoRA.py