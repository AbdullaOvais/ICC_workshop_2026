import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from openTSNE import TSNE
from dotenv import load_dotenv
import warnings
warnings.filterwarnings('ignore')

os.environ["OPENBLAS_NUM_THREADS"] = "64"

# ===============================
# Load Environment Variables
# ===============================
load_dotenv()
TIME_STEPS = int(os.getenv('Context_TIME_STEP', 10))
BATCH_SIZE = int(os.getenv('Context_BATCH_SIZE', 64))
THRESHOLD_PERC = float(os.getenv('Context_Perc', 99.9))
NUM_EPOCHS = int(os.getenv('Context_NUM_EPOCHS', 500))
EARLY_STOPPING_PATIENCE = int(os.getenv('Context_EARLY_STOPPING_PATIENCE', 20))
DEVICE_STR = os.getenv('Context_DEVICE', 'cuda')
DEVICE = DEVICE_STR if torch.cuda.is_available() else "cpu"

print(f"Configuration loaded from .env:")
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
RAW_TRAIN_FILE = "dataset/normal_3cu4_4du4.csv"
RAW_TEST_FILE = "dataset/test_3cu4_4du4_actual.csv"
MODEL_CHECKPOINT = "../checkpoints/best_model.pt"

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
# 2. Preprocessing & Sequence Creation (Pair-Aware)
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


# --- MISSING FUNCTION ADDED HERE ---
def create_sequences(data, labels, pair_ids, time_steps):
    X_seq, y_lab = [], []
    unique_pairs = pair_ids.unique()
    for pair in unique_pairs:
        mask = (pair_ids == pair)
        pair_data = data[mask].values
        pair_labels = labels[mask].values
        
        if len(pair_data) > time_steps:
            for i in range(len(pair_data) - time_steps):
                X_seq.append(pair_data[i : i + time_steps])
                y_lab.append(pair_labels[i + time_steps - 1])
                
    return np.array(X_seq), np.array(y_lab)

# ===============================
# 2. LSTM Autoencoder with Attention
# ===============================
class LSTMAutoEncoder(nn.Module):
    """
    LSTM-based Autoencoder with Multi-Head Attention.
    - Bidirectional encoder for capturing temporal context
    - Attention mechanism for focusing on important time steps
    - Decoding to reconstruct input sequences
    """
    def __init__(self, seq_len, n_features):
        super(LSTMAutoEncoder, self).__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        hidden_size = 64
        
        # Encoder: Bidirectional LSTM
        self.encoder = nn.LSTM(
            n_features, hidden_size, batch_first=True, bidirectional=True
        )
        
        # Attention: Multi-head attention for feature weighting
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size*2, num_heads=8, batch_first=True
        )
        
        # Decoder: Bidirectional LSTM
        self.decoder_lstm = nn.LSTM(
            hidden_size*2, hidden_size*2, batch_first=True, bidirectional=True
        )
        
        # Output layer: Project back to input dimension
        self.output_layer = nn.Linear(hidden_size*4, n_features)

    def forward(self, x):
        # Encoder
        encoder_outputs, _ = self.encoder(x)
        
        # Attention
        attn_output, _ = self.attention(
            encoder_outputs, encoder_outputs, encoder_outputs
        )
        
        # Decoder
        x_decoded, _ = self.decoder_lstm(attn_output)
        
        # Output
        return self.output_layer(x_decoded)
    
    def get_latent_features(self, x):
        # 1. Pass through Encoder
        encoder_outputs, _ = self.encoder(x)
        
        # 2. Pass through Attention
        attn_output, _ = self.attention(
            encoder_outputs, encoder_outputs, encoder_outputs
        )
        
        # 3. Flatten or Mean Pool to get a single vector per window
        # We take the mean across the time dimension (Time_Steps)
        # Shape: (Batch_Size, Hidden_Size*2)
        latent_vector = attn_output.mean(dim=1)
        
        return latent_vector

# ===============================
# 4. Main Execution Flow
# ===============================
if __name__ == "__main__":
    # A. Load Data
   # Correct (Unpacks all 4 values)
    # We ignore 'is_fault' and 'metadata' for training data using '_'
    X_train_raw, _, _, _ = load_and_preprocess(RAW_TRAIN_FILE, is_raw=True)

    # For test data, we need 'y_test' (fault labels) and 'test_pairs' (pair_id)
    # We ignore 'metadata' using '_'
    X_test_raw, y_test, _, test_pairs = load_and_preprocess(RAW_TEST_FILE, is_raw=True)
        # B. Scale
    scaler = StandardScaler()
    scaler.fit(X_train_raw)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test_raw), columns=X_test_raw.columns)
    X_test_scaled['pair_id'] = test_pairs.values

    # C. Sequence Creation
    print("Creating sequences...")
    X_test_seq, y_test_seq = create_sequences(
        X_test_scaled.drop(columns=['pair_id']), y_test, test_pairs, TIME_STEPS
    )
    X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32).to(DEVICE)

    # D. Load Model
    print(f"Loading Model from {MODEL_CHECKPOINT}...")
    n_features = X_train_raw.shape[1]
    model = LSTMAutoEncoder(TIME_STEPS, n_features).to(DEVICE)
    
    # Safe loading for checkpoints
    checkpoint = torch.load(MODEL_CHECKPOINT, map_location=DEVICE)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint) # Fallback for older saves
        
    model.eval()

    # E. Extract Latent Features
    print("Extracting Latent Features...")
    latent_vectors = []
    BATCH_SIZE = 64
    with torch.no_grad():
        for i in range(0, len(X_test_tensor), BATCH_SIZE):
            batch = X_test_tensor[i : i + BATCH_SIZE]
            features = model.get_latent_features(batch)
            latent_vectors.append(features.cpu().numpy())

    latent_vectors = np.concatenate(latent_vectors, axis=0)
    print(f"Latent Space Shape: {latent_vectors.shape}")

    # # F. Run t-SNE
    # for p in [10, 20, 30, 50]:
    # tsne = TSNE(n_components=2, perplexity=p, random_state=42)
    # emb = tsne.fit(latent_vectors)
    # plot(emb)
    
    

    perplexities = [30, 50]
    seeds = [0, 42, 123]

    for p in perplexities:
        for seed in seeds:
            tsne = TSNE(
                n_components=2,
                perplexity=p,
                learning_rate=200,
                n_iter=1000,
                initialization="pca",   # ✅ openTSNE uses this
                random_state=seed
            )

            emb = tsne.fit(latent_vectors)

            plt.figure(figsize=(6, 5))
            plt.scatter(
                emb[y_test_seq == 0, 0],
                emb[y_test_seq == 0, 1],
                s=5, alpha=0.3, label="Normal"
            )
            plt.scatter(
                emb[y_test_seq == 1, 0],
                emb[y_test_seq == 1, 1],
                s=10, alpha=0.6, label="Anomaly"
            )

            plt.title(
                f"t-SNE of Context AE Latent Space "
                f"(perplexity={p}, seed={seed})"
            )
            plt.xlabel("Latent Dim 1")
            plt.ylabel("Latent Dim 2")
            plt.legend()

            out_file = f"Latent_tSNE_Context_AE_p{p}_seed{seed}.png"
            plt.savefig(out_file, dpi=300)
            plt.close()

            print(f"✅ Saved {out_file}")
