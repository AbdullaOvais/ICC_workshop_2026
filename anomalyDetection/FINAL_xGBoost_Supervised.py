import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, recall_score, f1_score, roc_auc_score, precision_recall_curve, roc_curve
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
import warnings
warnings.filterwarnings('ignore')

from scripts.analysis_utils import run_comprehensive_analysis

# ===============================
# Load Environment Variables
# ===============================
load_dotenv()
TIME_STEPS = int(os.getenv('Context_TIME_STEP', 10))
BATCH_SIZE = int(os.getenv('Context_BATCH_SIZE', 64))
THRESHOLD_PERC = float(os.getenv('Context_Perc', 99.9))
N_ESTIMATORS = int(os.getenv('XGB_N_ESTIMATORS', 100))
MAX_DEPTH = int(os.getenv('XGB_MAX_DEPTH', 6))
LEARNING_RATE = float(os.getenv('XGB_LEARNING_RATE', 0.1))
SUBSAMPLE = float(os.getenv('XGB_SUBSAMPLE', 1.0))
COLSAMPLE_BYTREE = float(os.getenv('XGB_COLSAMPLE_BYTREE', 1.0))
REG_ALPHA = float(os.getenv('XGB_REG_ALPHA', 0))
REG_LAMBDA = float(os.getenv('XGB_REG_LAMBDA', 1))
RANDOM_STATE = int(os.getenv('XGB_RANDOM_STATE', 42))

print(f"Configuration loaded from .env:")
print(f"  TIME_STEPS: {TIME_STEPS}")
print(f"  BATCH_SIZE: {BATCH_SIZE}")
print(f"  THRESHOLD_PERC: {THRESHOLD_PERC}")
print(f"  N_ESTIMATORS: {N_ESTIMATORS}")
print(f"  MAX_DEPTH: {MAX_DEPTH}")
print(f"  LEARNING_RATE: {LEARNING_RATE}")
print(f"  SUBSAMPLE: {SUBSAMPLE}")
print(f"  COLSAMPLE_BYTREE: {COLSAMPLE_BYTREE}")
print(f"  REG_ALPHA: {REG_ALPHA}")
print(f"  REG_LAMBDA: {REG_LAMBDA}")
print(f"  RANDOM_STATE: {RANDOM_STATE}")

# ===============================
# Reproducibility (Scientific Seed)
# ===============================
def set_seed(seed=42):
    np.random.seed(seed)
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
    For supervised learning, we'll flatten these sequences into feature vectors.
    """
    X_seq, y_lab, pair_seq = [], [], []
    unique_pairs = pair_ids.unique()
    
    # Process each CU-DU pair independently
    for pair in unique_pairs:
        mask = (pair_ids == pair)
        pair_data = data[mask].reset_index(drop=True)  # Get ONLY this pair's data
        pair_labels = labels[mask]  # Get ONLY this pair's labels (numpy array)
        
        # Only create sequences if we have enough data points for this pair
        if len(pair_data) > time_steps:
            # Create sliding windows WITHIN this pair only
            for i in range(len(pair_data) - time_steps):
                X_seq.append(pair_data.iloc[i : i + time_steps].values)
                y_lab.append(pair_labels[i + time_steps - 1])
                pair_seq.append(pair)
                
    return np.array(X_seq), np.array(y_lab), np.array(pair_seq)

def flatten_sequences_for_xgboost(X_seq):
    """
    Flatten sequences for XGBoost.
    Convert from [n_samples, time_steps, n_features] to [n_samples, time_steps * n_features]
    """
    n_samples, time_steps, n_features = X_seq.shape
    return X_seq.reshape(n_samples, time_steps * n_features)

# ===============================
# MAIN EXECUTION FUNCTION
# ===============================
def main():
    # Load and Combine Both Datasets
    print("\n" + "="*60)
    print("LOADING AND COMBINING DATASETS FOR SUPERVISED LEARNING")
    print("="*60)
    
    # Load both datasets
    X_normal_raw, y_normal, normal_meta, normal_pairs = load_and_preprocess(RAW_TRAIN_FILE, is_raw=True)
    X_test_raw, y_test, test_meta, test_pairs = load_and_preprocess(RAW_TEST_FILE, is_raw=True)
    
    print(f"Normal dataset shape: {X_normal_raw.shape}")
    print(f"Test dataset shape: {X_test_raw.shape}")
    print(f"Normal samples: {(y_normal == 0).sum()}, Anomalies: {(y_normal > 0).sum()}")
    print(f"Test samples: Normal={(y_test == 0).sum()}, Anomalies={(y_test > 0).sum()}")
    
    # Combine both datasets
    print("\nCombining datasets...")
    X_combined = pd.concat([X_normal_raw, X_test_raw], axis=0, ignore_index=True)
    y_combined = np.concatenate([y_normal, y_test])
    meta_combined = pd.concat([normal_meta, test_meta], axis=0, ignore_index=True)
    pairs_combined = pd.concat([normal_pairs, test_pairs], axis=0, ignore_index=True)
    
    print(f"Combined dataset shape: {X_combined.shape}")
    print(f"Combined pairs: {pairs_combined.unique()}")
    print(f"Combined samples: Normal={(y_combined == 0).sum()}, Anomalies={(y_combined > 0).sum()}")
    
    # Stratified split to ensure both train and test have normal and anomaly samples
    print("\nCreating stratified train/test split...")
    train_indices, test_indices = train_test_split(
        np.arange(len(X_combined)), 
        test_size=0.3, 
        random_state=42, 
        stratify=y_combined
    )
    
    X_train_raw = X_combined.iloc[train_indices].reset_index(drop=True)
    X_test_raw = X_combined.iloc[test_indices].reset_index(drop=True)
    y_train = y_combined[train_indices]
    y_test = y_combined[test_indices]
    train_meta = meta_combined.iloc[train_indices].reset_index(drop=True)
    test_meta = meta_combined.iloc[test_indices].reset_index(drop=True)
    train_pairs = pairs_combined.iloc[train_indices].reset_index(drop=True)
    test_pairs = pairs_combined.iloc[test_indices].reset_index(drop=True)
    
    print(f"Training data shape: {X_train_raw.shape}")
    print(f"Test data shape: {X_test_raw.shape}")
    print(f"Training pairs: {train_pairs.unique()}")
    print(f"Test pairs: {test_pairs.unique()}")
    print(f"Training samples: Normal={(y_train == 0).sum()}, Anomalies={(y_train > 0).sum()}")
    print(f"Test samples: Normal={(y_test == 0).sum()}, Anomalies={(y_test > 0).sum()}")
    
    # Fit scaler on Training data
    print("\n" + "="*60)
    print("PREPROCESSING AND SEQUENCE CREATION")
    print("="*60)
    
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
    
    # Flatten sequences for XGBoost
    print("\nFlattening sequences for XGBoost...")
    X_train_flat = flatten_sequences_for_xgboost(X_train_seq)
    X_test_flat = flatten_sequences_for_xgboost(X_test_seq)
    
    print(f"Flattened training data: {X_train_flat.shape}")
    print(f"Flattened test data: {X_test_flat.shape}")
    
    print(f"Training label distribution: Normal={np.sum(y_train_seq == 0)}, Anomaly={np.sum(y_train_seq == 1)}")
    print(f"Test label distribution: Normal={np.sum(y_test_seq == 0)}, Anomaly={np.sum(y_test_seq == 1)}")
    
    # Train/Validation Split for both normal AND anomaly samples (supervised learning)
    X_train_train, X_train_val, y_train_train, y_train_val = train_test_split(
        X_train_flat, y_train_seq, test_size=0.2, random_state=42, stratify=y_train_seq
    )
    print(f"Train set: {X_train_train.shape}, Validation set: {X_train_val.shape}")
    print(f"Train labels: Normal={np.sum(y_train_train == 0)}, Anomaly={np.sum(y_train_train == 1)}")
    print(f"Val labels: Normal={np.sum(y_train_val == 0)}, Anomaly={np.sum(y_train_val == 1)}")
    
    # ===============================
    # 2. XGBoost Supervised Model
    # ===============================
    print("\n" + "="*60)
    print("INITIALIZING XGBOOST SUPERVISED MODEL")
    print("="*60)
    
    # Calculate scale_pos_weight for class imbalance
    n_negative = np.sum(y_train_train == 0)
    n_positive = np.sum(y_train_train == 1)
    scale_pos_weight = n_negative / n_positive if n_positive > 0 else 1.0
    
    # Initialize XGBoost Classifier
    model = xgb.XGBClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE_BYTREE,
        reg_alpha=REG_ALPHA,
        reg_lambda=REG_LAMBDA,
        random_state=RANDOM_STATE,
        n_jobs=-1,  # Use all available cores
        verbosity=1,
        objective='binary:logistic',
        eval_metric='auc',
        scale_pos_weight=scale_pos_weight,  # Handle class imbalance
        early_stopping_rounds=50
    )
    
    print(f"Model Configuration:")
    print(f"  N Estimators: {N_ESTIMATORS}")
    print(f"  Max Depth: {MAX_DEPTH}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Subsample: {SUBSAMPLE}")
    print(f"  Colsample Bytree: {COLSAMPLE_BYTREE}")
    print(f"  Reg Alpha: {REG_ALPHA}")
    print(f"  Reg Lambda: {REG_LAMBDA}")
    print(f"  Random State: {RANDOM_STATE}")
    print(f"  Scale Pos Weight: {scale_pos_weight:.4f}")
    print(f"  Input Features: {X_train_flat.shape[1]} (time_steps * features)")
    print(f"  Early Stopping Rounds: 50")
    
    # ===============================
    # 3. Training (Supervised)
    # ===============================
    print("\n" + "="*60)
    print(f"SUPERVISED TRAINING: {X_train_train.shape[0]} samples (normal + anomaly)")
    print("="*60)
    
    # Fit the model on both normal and anomaly data with validation set for early stopping
    print("Fitting XGBoost on labeled training data...")
    model.fit(
        X_train_train, y_train_train,
        eval_set=[(X_train_val, y_train_val)],
        verbose=False
    )
    print("Training completed!")
    print(f"Best iteration: {model.best_iteration}")
    print(f"Best validation AUC: {model.best_score:.4f}")
    
    # ===============================
    # 4. Validation & Performance Assessment
    # ===============================
    print("\n" + "="*60)
    print("VALIDATION & PERFORMANCE ASSESSMENT")
    print("="*60)
    
    # Get predictions and probabilities
    y_val_pred = model.predict(X_train_val)
    y_val_proba = model.predict_proba(X_train_val)[:, 1]  # Probability of positive class
    
    y_test_pred = model.predict(X_test_flat)
    y_test_proba = model.predict_proba(X_test_flat)[:, 1]  # Probability of positive class
    
    print("Validation Set Performance:")
    print(classification_report(y_train_val, y_val_pred, target_names=['Normal', 'Anomaly']))
    
    # Calculate AUC
    val_auc = roc_auc_score(y_train_val, y_val_proba) if len(np.unique(y_train_val)) > 1 else 0.5
    test_auc = roc_auc_score(y_test_seq, y_test_proba) if len(np.unique(y_test_seq)) > 1 else 0.5
        
    print(f"Validation AUC-ROC: {val_auc:.4f}")
    print(f"Test AUC-ROC: {test_auc:.4f}")
    
    print(f"Test Predictions - Normal: {(y_test_pred == 0).sum()}, Anomalies: {(y_test_pred > 0).sum()}")
    print(f"Ground Truth - Normal: {(y_test_seq == 0).sum()}, Anomalies: {(y_test_seq > 0).sum()}")
    
    # ===============================
    # 5. Global Evaluation
    # ===============================
    print("\n" + "="*60)
    print("GLOBAL CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_test_seq, y_test_pred, target_names=['Normal', 'Anomaly']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test_seq, y_test_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Normal', 'Anomaly'],
        yticklabels=['Normal', 'Anomaly'],
        cbar_kws={'label': 'Count'}
    )
    plt.title(f"XGBoost Supervised Confusion Matrix (AUC: {test_auc:.4f})")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.savefig("XGBoost_Supervised_CM_Pairwise_1.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Confusion matrix plot saved as 'XGBoost_Supervised_CM_Pairwise_1.png'")
    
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
            sliced_meta = p_meta.iloc[TIME_STEPS-1 : -1].copy()
            aligned_meta_list.append(sliced_meta)
    
    df_analysis = pd.concat(aligned_meta_list).reset_index(drop=True)
    
    # Double check alignment
    if len(df_analysis) != len(y_test_pred):
        print(f"WARNING: Alignment mismatch! Meta: {len(df_analysis)}, Preds: {len(y_test_pred)}")
        min_len = min(len(df_analysis), len(y_test_pred))
        df_analysis = df_analysis.iloc[:min_len]
        y_test_pred = y_test_pred[:min_len]
        y_test_seq = y_test_seq[:min_len]
        y_test_proba = y_test_proba[:min_len]
    
    # Add results to the analysis dataframe
    df_analysis['Actual'] = y_test_seq
    df_analysis['Predicted'] = y_test_pred
    df_analysis['Probability'] = y_test_proba
    
    # --- B. GENERATE REPORT ---
    pairwise_results = []
    stress_map = {1: 'CPU', 2: 'Memory', 3: 'Network'}
    
    for pair in df_analysis['pair_id'].unique():
        subset = df_analysis[df_analysis['pair_id'] == pair]
        
        print(f"\n>>> Pair: {pair}")
        print(f"    Samples: {len(subset)}")
        
        # 1. Standard Metrics
        print(classification_report(
            subset['Actual'], subset['Predicted'], target_names=['Normal', 'Anomaly'], zero_division=0
        ))
        
        tn, fp, fn, tp = confusion_matrix(subset['Actual'], subset['Predicted'], labels=[0,1]).ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = f1_score(subset['Actual'], subset['Predicted'], zero_division=0)
        pair_auc = roc_auc_score(subset['Actual'], subset['Probability']) if len(subset['Actual'].unique()) > 1 else 0
        
        pairwise_results.append({
            'Pair': pair, 
            'Recall': recall, 
            'F1': f1, 
            'AUC': pair_auc,
            'TP': tp, 
            'FP': fp, 
            'FN': fn,
            'TN': tn
        })
        
        # 2. Stress Type Analysis
        print(f"    --- Breakdown by Stress Type for {pair} ---")
        
        for val, name in stress_map.items():
            type_mask = (subset['label_cu_stress_type'] == val) | (subset['label_du_stress_type'] == val)
            
            total_stress_samples = type_mask.sum()
            
            if total_stress_samples > 0:
                detected = subset.loc[type_mask, 'Predicted'].sum()
                type_recall = detected / total_stress_samples
                print(f"      > {name} Stress: Recall={type_recall:.4f} ({detected}/{total_stress_samples})")
            else:
                print(f"      > {name} Stress: No samples found")
    
    # Save detailed results
    df_analysis.to_csv("XGBoost_Supervised_Detailed_Analysis_1.csv", index=False)
    
    pairwise_df = pd.DataFrame(pairwise_results)
    
    # ===============================
    # COMPREHENSIVE PER-PAIR & PER-FAULT ANALYSIS
    # ===============================
    analysis_results = run_comprehensive_analysis(df_analysis, model_name="XGBoost_Supervised")
    
    # ===============================
    # 7. Visualization
    # ===============================
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    # Probability Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Validation Probability Distribution
    axes[0].hist(y_val_proba[y_train_val == 0], bins=50, alpha=0.7, color='green', label='Normal', edgecolor='black')
    axes[0].hist(y_val_proba[y_train_val == 1], bins=50, alpha=0.7, color='red', label='Anomaly', edgecolor='black')
    axes[0].set_xlabel('Probability of Anomaly')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Validation Set Probability Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Test Probability Distribution
    axes[1].hist(y_test_proba[y_test_seq == 0], bins=50, alpha=0.7, color='green', label='Normal', edgecolor='black')
    axes[1].hist(y_test_proba[y_test_seq == 1], bins=50, alpha=0.7, color='red', label='Anomaly', edgecolor='black')
    axes[1].set_xlabel('Probability of Anomaly')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Test Set Probability Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("XGBoost_Supervised_Probability_Distributions_1.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Probability distribution plot saved as 'XGBoost_Supervised_Probability_Distributions_1.png'")
    
    # ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Validation ROC
    fpr_val, tpr_val, _ = roc_curve(y_train_val, y_val_proba)
    axes[0].plot(fpr_val, tpr_val, color='blue', linewidth=2, label=f'ROC Curve (AUC = {val_auc:.3f})')
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('Validation ROC Curve')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Test ROC
    fpr_test, tpr_test, _ = roc_curve(y_test_seq, y_test_proba)
    axes[1].plot(fpr_test, tpr_test, color='red', linewidth=2, label=f'ROC Curve (AUC = {test_auc:.3f})')
    axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('Test ROC Curve')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("XGBoost_Supervised_ROC_Curves.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("ROC curves plot saved as 'XGBoost_Supervised_ROC_Curves.png'")
    
    # Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Validation PR
    precision_val, recall_val, _ = precision_recall_curve(y_train_val, y_val_proba)
    axes[0].plot(recall_val, precision_val, color='blue', linewidth=2)
    axes[0].set_xlabel('Recall')
    axes[0].set_ylabel('Precision')
    axes[0].set_title('Validation Precision-Recall Curve')
    axes[0].grid(True, alpha=0.3)
    
    # Test PR
    precision_test, recall_test, _ = precision_recall_curve(y_test_seq, y_test_proba)
    axes[1].plot(recall_test, precision_test, color='red', linewidth=2)
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].set_title('Test Precision-Recall Curve')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("XGBoost_Supervised_PR_Curves.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Precision-Recall curves plot saved as 'XGBoost_Supervised_PR_Curves.png'")
    
    # Pairwise Performance Comparison
    if len(pairwise_df) > 0:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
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
        
        # AUC comparison
        axes[2].bar(pairwise_df['Pair'], pairwise_df['AUC'], color='gold', edgecolor='black')
        axes[2].set_ylabel('AUC-ROC')
        axes[2].set_title('AUC-ROC by Pair')
        axes[2].set_ylim(0, 1.1)
        axes[2].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig("XGBoost_Supervised_Pairwise_Performance_1.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("Pairwise performance plot saved as 'XGBoost_Supervised_Pairwise_Performance_1.png'")
    
    # Feature Importance (XGBoost specific)
    feature_names = [f"t{t}_f{f}" for t in range(TIME_STEPS) for f in range(X_train_raw.shape[1])]
    feature_importance = model.feature_importances_
    
    # Plot top 20 most important features
    top_indices = np.argsort(feature_importance)[-20:]
    
    plt.figure(figsize=(12, 8))
    plt.barh(range(len(top_indices)), feature_importance[top_indices])
    plt.xlabel('Feature Importance')
    plt.title('Top 20 Most Important Features (XGBoost)')
    plt.yticks(range(len(top_indices)), [feature_names[i][:30] + '...' if len(feature_names[i]) > 30 else feature_names[i] for i in top_indices])
    plt.tight_layout()
    plt.savefig("XGBoost_Supervised_Feature_Importance.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Feature importance plot saved as 'XGBoost_Supervised_Feature_Importance.png'")
    
    # Training History (Validation Loss)
    results = model.evals_result()
    if 'validation_0' in results:
        plt.figure(figsize=(10, 6))
        plt.plot(results['validation_0']['auc'], label='Validation AUC', linewidth=2)
        plt.axvline(model.best_iteration, color='red', linestyle='--', label=f'Best Iteration ({model.best_iteration})')
        plt.xlabel('Boosting Round')
        plt.ylabel('AUC Score')
        plt.title('XGBoost Training Progress')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("XGBoost_Supervised_Training_History.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("Training history plot saved as 'XGBoost_Supervised_Training_History.png'")
    
    # Probability Timeline per Pair
    unique_pairs = np.unique(test_seq_pairs)
    fig, axes = plt.subplots(len(unique_pairs), 1, figsize=(15, 4*len(unique_pairs)))
    if len(unique_pairs) == 1:
        axes = [axes]
    
    for i, pair in enumerate(unique_pairs):
        mask = (test_seq_pairs == pair)
        pair_proba = y_test_proba[mask]
        pair_true = y_test_seq[mask]
        
        axes[i].plot(pair_proba, label='Probability', color='blue', alpha=0.7, linewidth=1)
        axes[i].axhline(0.5, color='red', linestyle='--', label='Decision Threshold: 0.5', linewidth=2)
        axes[i].scatter(np.where(pair_true > 0)[0], pair_proba[pair_true > 0], 
                       color='red', s=50, label='True Anomalies', zorder=5)
        axes[i].set_ylabel('Probability of Anomaly')
        axes[i].set_title(f'Anomaly Detection Timeline - Pair: {pair}')
        axes[i].legend(loc='upper right')
        axes[i].grid(True, alpha=0.3)
        axes[i].set_ylim(0, 1)
    
    plt.xlabel('Time Index')
    plt.tight_layout()
    plt.savefig("XGBoost_Supervised_Probability_Timeline.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Probability timeline plot saved as 'XGBoost_Supervised_Probability_Timeline.png'")
    
    # ===============================
    # 8. Final Summary Report
    # ===============================
    print("\n" + "="*60)
    print("FINAL SUMMARY REPORT")
    print("="*60)
    print(f"\nModel Configuration:")
    print(f"  Time Steps: {TIME_STEPS}")
    print(f"  N Estimators: {N_ESTIMATORS}")
    print(f"  Max Depth: {MAX_DEPTH}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Subsample: {SUBSAMPLE}")
    print(f"  Colsample Bytree: {COLSAMPLE_BYTREE}")
    print(f"  Reg Alpha: {REG_ALPHA}")
    print(f"  Reg Lambda: {REG_LAMBDA}")
    print(f"  Scale Pos Weight: {scale_pos_weight:.4f}")
    print(f"  Best Iteration: {model.best_iteration}")
    print(f"  Best Validation AUC: {model.best_score:.4f}")
    
    print(f"\nGlobal Results:")
    tn, fp, fn, tp = confusion_matrix(y_test_seq, y_test_pred).ravel()
    print(f"  True Positives: {tp}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")
    print(f"  True Negatives: {tn}")
    print(f"  Recall (Sensitivity): {tp/(tp+fn):.4f}")
    print(f"  Specificity: {tn/(tn+fp):.4f}")
    print(f"  Precision: {tp/(tp+fp) if (tp+fp) > 0 else 0:.4f}")
    print(f"  F1 Score: {f1_score(y_test_seq, y_test_pred, zero_division=0):.4f}")
    print(f"  AUC-ROC: {test_auc:.4f}")
    
    print(f"\nPairwise Performance:")
    for idx, row in pairwise_df.iterrows():
        print(f"  {row['Pair']}: Recall={row['Recall']:.4f}, F1={row['F1']:.4f}, AUC={row['AUC']:.4f}, TP={int(row['TP'])}, FP={int(row['FP'])}, FN={int(row['FN'])}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE - SUPERVISED XGBOOST (COMBINED DATASETS)")
    print("="*60)
    print("\nDataset Information:")
    print(f"  Combined both normal and test datasets for supervised learning")
    print(f"  Total samples: {len(X_combined)}")
    print(f"  Train/Test split: 70%/30%")
    print(f"  Stratified to ensure both normal and anomaly samples in both sets")
    print("\nGenerated Files:")
    print("  - XGBoost_Supervised_CM_Pairwise_1.png")
    print("  - XGBoost_Supervised_Probability_Distributions_1.png")
    print("  - XGBoost_Supervised_ROC_Curves.png")
    print("  - XGBoost_Supervised_PR_Curves.png")
    print("  - XGBoost_Supervised_Pairwise_Performance_1.png")
    print("  - XGBoost_Supervised_Feature_Importance.png")
    print("  - XGBoost_Supervised_Training_History.png")
    print("  - XGBoost_Supervised_Probability_Timeline.png")
    print("  - XGBoost_Supervised_Detailed_Analysis_1.csv")

if __name__ == "__main__":
    main()
