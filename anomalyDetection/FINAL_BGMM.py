import os

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.mixture import BayesianGaussianMixture
from sklearn.metrics import classification_report, confusion_matrix, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
import warnings
import pickle
warnings.filterwarnings('ignore')

from scripts.analysis_utils import run_comprehensive_analysis


# Load Environment Variables
# ===============================
load_dotenv()
TIME_STEPS = int(os.getenv('JVGAN_TIME_STEP', 10))
THRESHOLD_PERC = float(os.getenv('JVGAN_Perc', 99.9))

print("Configuration loaded from .env:")
print(f"  TIME_STEPS: {TIME_STEPS}")
print(f"  THRESHOLD_PERC: {THRESHOLD_PERC}")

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
    
    # Metadata for pairwise tracking - INCLUDE stress type columns
    if 'Timestamp' in df.columns:
        metadata = df[['Timestamp', 'pair_id', 'label_cu_stress_type', 'label_du_stress_type']].copy()
    else:
        metadata = df[['pair_id', 'label_cu_stress_type', 'label_du_stress_type']].copy()
    
    pair_ids = df['pair_id']
    
    # Drop non-numeric and identity columns
    X = df.drop(columns=LABEL_COLS + ["Timestamp", "pair_id"], errors="ignore")
    
    # Fill missing values and handle infinities
    X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    
    # Apply diff to capture rate changes
    X = X.diff().fillna(0).clip(lower=0)
    
    return X, is_fault, metadata, pair_ids

def create_group_aware_sequences(data, labels, pair_ids, metadata, time_steps):
    """
    Create sequences ensuring they don't cross between different CU-DU pairs.
    CRITICAL: Each window is created ONLY from data within a single pair.
    Also returns aligned metadata for each sequence.
    """
    X_seq, y_lab, pair_seq, meta_seq = [], [], [], []
    unique_pairs = pair_ids.unique()
    
    # Process each CU-DU pair independently
    for pair in unique_pairs:
        mask = (pair_ids == pair)
        pair_data = data[mask].reset_index(drop=True)
        pair_labels = labels[mask].reset_index(drop=True).values
        pair_meta = metadata[mask].reset_index(drop=True)
        
        # Only create sequences if we have enough data points for this pair
        if len(pair_data) > time_steps:
            # Create sliding windows WITHIN this pair only
            for i in range(len(pair_data) - time_steps):
                X_seq.append(pair_data.iloc[i : i + time_steps].values)
                y_lab.append(pair_labels[i + time_steps - 1])
                pair_seq.append(pair)
                # Store the metadata at the end of the sequence window
                meta_seq.append(pair_meta.iloc[i + time_steps - 1])
                
    return np.array(X_seq), np.array(y_lab), np.array(pair_seq), pd.DataFrame(meta_seq)

# ===============================
# MAIN EXECUTION FUNCTION
# ===============================
def main():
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
    X_train_seq, y_train_seq, train_seq_pairs, train_seq_meta = create_group_aware_sequences(
        X_train_scaled_df.drop(columns=['pair_id']), y_train, train_pairs, train_meta, TIME_STEPS
    )
    X_test_seq, y_test_seq, test_seq_pairs, test_seq_meta = create_group_aware_sequences(
        X_test_scaled_df.drop(columns=['pair_id']), y_test, test_pairs, test_meta, TIME_STEPS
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
    
    # ===============================
    # 3. Flatten Sequences for BGM
    # ===============================
    # BGM works on flat feature vectors, so we flatten the sequences
    print("\n" + "="*60)
    print("FLATTENING SEQUENCES FOR BAYESIAN GAUSSIAN MIXTURE")
    print("="*60)
    
    X_train_train_flat = X_train_train.reshape(X_train_train.shape[0], -1)
    X_train_val_flat = X_train_val.reshape(X_train_val.shape[0], -1)
    X_test_flat = X_test_seq.reshape(X_test_seq.shape[0], -1)
    
    print(f"Flattened training shape: {X_train_train_flat.shape}")
    print(f"Flattened validation shape: {X_train_val_flat.shape}")
    print(f"Flattened test shape: {X_test_flat.shape}")
    
    # ===============================
    # 4. Initialize and Train Bayesian Gaussian Mixture Model
    # ===============================
    print("\n" + "="*60)
    print("INITIALIZING BAYESIAN GAUSSIAN MIXTURE MODEL")
    print("="*60)
    
    # BGM Parameters
    n_components = 10  # Number of mixture components
    covariance_type = 'diag'  # Full covariance matrix
    max_iter = 50
    n_init = 5
    
    print("Model Configuration:")
    print(f"  Model Type: Bayesian Gaussian Mixture")
    print(f"  Number of Components: {n_components}")
    print(f"  Covariance Type: {covariance_type}")
    print(f"  Max Iterations: {max_iter}")
    print(f"  Number of Initializations: {n_init}")
    print(f"  Sequence Length: {TIME_STEPS}")
    print(f"  Feature Dimension per Timestep: {X_train_seq.shape[2]}")
    print(f"  Total Flattened Dimension: {X_train_train_flat.shape[1]}")
    
    # Initialize BGM
    bgm = BayesianGaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        max_iter=max_iter,
        n_init=n_init,
        weight_concentration_prior_type='dirichlet_process',
        weight_concentration_prior=1e-2,  # encourages pruning
        random_state=42,
        verbose=1,
        verbose_interval=10
    )
    
    # Train BGM on normal data
    print("\n" + "="*60)
    print(f"TRAINING BGM ON {X_train_train_flat.shape[0]} NORMAL SEQUENCES")
    print("="*60)
    
    bgm.fit(X_train_train_flat)
    
    print(f"\nTraining completed.")
    print(f"Converged: {bgm.converged_}")
    print(f"Number of iterations: {bgm.n_iter_}")
    print(f"Lower bound: {bgm.lower_bound_:.4f}")
    
    # Save model
    model_path = "BGM_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(bgm, f)
    print(f"Model saved to {model_path}")
    
    # ===============================
    # 5. Validation & Threshold Optimization
    # ===============================
    print("\n" + "="*60)
    print("VALIDATION & THRESHOLD OPTIMIZATION")
    print("="*60)
    
    # Calculate negative log-likelihood as anomaly score
    # (lower likelihood = higher anomaly score)
    train_val_scores = -bgm.score_samples(X_train_val_flat)
    test_scores = -bgm.score_samples(X_test_flat)
    
    print(f"Validation Scores - Mean: {train_val_scores.mean():.6f}, Std: {train_val_scores.std():.6f}")
    print(f"Test Scores - Mean: {test_scores.mean():.6f}, Std: {test_scores.std():.6f}")
    
    # Set threshold at specified percentile of validation normal scores
    threshold = np.percentile(train_val_scores, THRESHOLD_PERC)
    print(f"\nThreshold set at {THRESHOLD_PERC}th percentile: {threshold:.6f}")
    
    # Make predictions
    y_pred = (test_scores > threshold).astype(int)
    
    print(f"Predictions - Normal: {(y_pred == 0).sum()}, Anomalies: {(y_pred > 0).sum()}")
    print(f"Ground Truth - Normal: {(y_test_seq == 0).sum()}, Anomalies: {(y_test_seq > 0).sum()}")
    
    # ===============================
    # 6. Global Evaluation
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
    plt.savefig("BGM_CM_Pairwise.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Confusion matrix plot saved as 'BGM_CM_Pairwise.png'")
    
    # ===============================
    # 7. Pairwise & Stress Type Performance Breakdown
    # ===============================
    print("\n" + "="*60)
    print("PAIRWISE & STRESS TYPE BREAKDOWN")
    print("="*60)
    
    # Use the properly aligned metadata from sequence creation
    df_analysis = test_seq_meta.copy()
    
    # Double check alignment length
    if len(df_analysis) != len(y_pred):
        print(f"WARNING: Alignment mismatch! Meta: {len(df_analysis)}, Preds: {len(y_pred)}")
        min_len = min(len(df_analysis), len(y_pred))
        df_analysis = df_analysis.iloc[:min_len].copy()
        y_pred = y_pred[:min_len]
        y_test_seq = y_test_seq[:min_len]
        test_scores = test_scores[:min_len]
        test_seq_pairs = test_seq_pairs[:min_len]
    
    # Add results to the analysis dataframe
    df_analysis['Actual'] = y_test_seq
    df_analysis['Predicted'] = y_pred
    df_analysis['AnomalyScore'] = test_scores
    
    # Ensure stress type columns are numeric for proper comparison
    if 'label_cu_stress_type' in df_analysis.columns:
        df_analysis['label_cu_stress_type'] = pd.to_numeric(df_analysis['label_cu_stress_type'], errors='coerce').fillna(0).astype(int)
    if 'label_du_stress_type' in df_analysis.columns:
        df_analysis['label_du_stress_type'] = pd.to_numeric(df_analysis['label_du_stress_type'], errors='coerce').fillna(0).astype(int)
    
    pairwise_results = []
    stress_map = {1: 'CPU', 2: 'Memory', 3: 'Network'}
    
    # --- B. GENERATE REPORT ---
    for pair in df_analysis['pair_id'].unique():
        subset = df_analysis[df_analysis['pair_id'] == pair]
        
        print(f"\n>>> Pair: {pair}")
        print(f"    Samples: {len(subset)}")
        print(classification_report(subset['Actual'], subset['Predicted'], target_names=['Normal', 'Anomaly'], zero_division=0))
        
        # Calculate metrics for CSV summary
        cm_pair = confusion_matrix(subset['Actual'], subset['Predicted'], labels=[0,1])
        if cm_pair.shape == (2, 2):
            tn, fp, fn, tp = cm_pair.ravel()
        else:
            tn = fp = fn = tp = 0
        
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = f1_score(subset['Actual'], subset['Predicted'], zero_division=0)
        pairwise_results.append({'Pair': pair, 'Recall': recall, 'F1': f1, 'TP': tp, 'FP': fp, 'FN': fn})
    
        # Stress Type Analysis - with safe column checking
        print(f"    --- Breakdown by Stress Type for {pair} ---")
        
        # Check if stress type columns exist
        if 'label_cu_stress_type' in subset.columns and 'label_du_stress_type' in subset.columns:
            for val, name in stress_map.items():
                # Mask rows where THIS pair had THIS specific stress type active
                try:
                    type_mask = (subset['label_cu_stress_type'] == val) | (subset['label_du_stress_type'] == val)
                    total_stress_samples = type_mask.sum()
                    
                    if total_stress_samples > 0:
                        detected = subset.loc[type_mask, 'Predicted'].sum()
                        type_recall = detected / total_stress_samples
                        print(f"      > {name} Stress: Recall={type_recall:.4f} ({detected}/{total_stress_samples})")
                    else:
                        print(f"      > {name} Stress: No samples found")
                except Exception as e:
                    print(f"      > {name} Stress: Error processing ({str(e)})")
        else:
            print(f"      > Stress type columns not available in metadata")
    
    # Save detailed results
    df_analysis.to_csv("BGM_Detailed_Analysis.csv", index=False)
    pairwise_df = pd.DataFrame(pairwise_results)
    pairwise_df.to_csv("BGM_Pairwise_Results.csv", index=False)
    
    # ===============================
    # COMPREHENSIVE PER-PAIR & PER-FAULT ANALYSIS
    # ===============================
    analysis_results = run_comprehensive_analysis(df_analysis, model_name="BGMM")
    
    # ===============================
    # 8. Visualization
    # ===============================
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    # Anomaly Score Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Validation Score Distribution
    axes[0].hist(train_val_scores, bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[0].axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
    axes[0].set_xlabel('Anomaly Score (Negative Log-Likelihood)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Validation Set Score Distribution (Normal Samples)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Test Score Distribution
    axes[1].hist(test_scores[y_test_seq == 0], bins=50, alpha=0.7, color='green', label='Normal', edgecolor='black')
    axes[1].hist(test_scores[y_test_seq > 0], bins=50, alpha=0.7, color='red', label='Anomaly', edgecolor='black')
    axes[1].axvline(threshold, color='black', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
    axes[1].set_xlabel('Anomaly Score (Negative Log-Likelihood)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Test Set Score Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("BGM_Score_Distributions.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Score distribution plot saved as 'BGM_Score_Distributions.png'")
    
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
        plt.savefig("BGM_Pairwise_Performance.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("Pairwise performance plot saved as 'BGM_Pairwise_Performance.png'")
    
    # Anomaly Score Timeline per Pair
    unique_pairs_test = np.unique(test_seq_pairs)
    if len(unique_pairs_test) > 0:
        fig, axes = plt.subplots(len(unique_pairs_test), 1, figsize=(15, 4*len(unique_pairs_test)))
        if len(unique_pairs_test) == 1:
            axes = [axes]
        
        for i, pair in enumerate(unique_pairs_test):
            mask = (test_seq_pairs == pair)
            pair_scores = test_scores[mask]
            pair_true = y_test_seq[mask]
            
            axes[i].plot(pair_scores, label='Anomaly Score', color='blue', alpha=0.7, linewidth=1)
            axes[i].axhline(threshold, color='red', linestyle='--', label=f'Threshold: {threshold:.4f}', linewidth=2)
            axes[i].scatter(np.where(pair_true > 0)[0], pair_scores[pair_true > 0], 
                           color='red', s=50, label='True Anomalies', zorder=5)
            axes[i].set_ylabel('Anomaly Score')
            axes[i].set_title(f'Anomaly Detection Timeline - Pair: {pair}')
            axes[i].legend(loc='upper right')
            axes[i].grid(True, alpha=0.3)
        
        plt.xlabel('Time Index')
        plt.tight_layout()
        plt.savefig("BGM_Score_Timeline.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("Score timeline plot saved as 'BGM_Score_Timeline.png'")
    else:
        print("Warning: No test sequence pairs found for timeline visualization")
    
    # ===============================
    # 9. Final Summary Report
    # ===============================
    print("\n" + "="*60)
    print("FINAL SUMMARY REPORT")
    print("="*60)
    print("\nModel Configuration:")
    print(f"  Time Steps: {TIME_STEPS}")
    print(f"  BGM Components: {n_components}")
    print(f"  Covariance Type: {covariance_type}")
    print(f"  Threshold Percentile: {THRESHOLD_PERC}")
    
    print("\nGlobal Results:")
    cm_global = confusion_matrix(y_test_seq, y_pred)
    if cm_global.shape == (2, 2):
        tn, fp, fn, tp = cm_global.ravel()
    else:
        tn = fp = fn = tp = 0
    
    print(f"  True Positives: {tp}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")
    print(f"  True Negatives: {tn}")
    print(f"  Recall (Sensitivity): {tp/(tp+fn) if (tp+fn) > 0 else 0:.4f}")
    print(f"  Specificity: {tn/(tn+fp) if (tn+fp) > 0 else 0:.4f}")
    print(f"  Precision: {tp/(tp+fp) if (tp+fp) > 0 else 0:.4f}")
    print(f"  F1 Score: {f1_score(y_test_seq, y_pred, zero_division=0):.4f}")
    
    print("\nPairwise Performance:")
    for idx, row in pairwise_df.iterrows():
        print(f"  {row['Pair']}: Recall={row['Recall']:.4f}, F1={row['F1']:.4f}, TP={int(row['TP'])}, FP={int(row['FP'])}, FN={int(row['FN'])}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE - PAIRWISE BAYESIAN GAUSSIAN MIXTURE")
    print("="*60)
    print("\nGenerated Files:")
    print("  - BGM_model.pkl")
    print("  - BGM_CM_Pairwise.png")
    print("  - BGM_Score_Distributions.png")
    print("  - BGM_Pairwise_Performance.png")
    print("  - BGM_Score_Timeline.png")
    print("  - BGM_Pairwise_Results.csv")
    print("  - BGM_Detailed_Analysis.csv")

if __name__ == "__main__":
    main()