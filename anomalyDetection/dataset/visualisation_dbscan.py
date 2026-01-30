"""
Online DBSCAN Clustering on Pairwise Windowed Data

This script implements the windowing approach from FINAL_JVGAN.py and applies
online DBSCAN clustering to the created windows. It maintains pair-aware
windowing to prevent cross-pair contamination.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
import warnings

warnings.filterwarnings('ignore')

# Constants from FINAL_JVGAN.py
TIME_STEPS = 10
RAW_TRAIN_FILE = "normal_3cu4_4du4.csv"
RAW_TEST_FILE = "test_3cu4_4du4_actual.csv"
LABEL_COLS = ['label_cu_stress', 'label_du_stress', 'label_cu_stress_type', 'label_du_stress_type']

# CU-DU pairs used in JVGAN
CU_DU_PAIRS = [
    {"cu": "srscu0", "du": "srsdu0"},
    {"cu": "srscu0", "du": "srsdu1"},
    # {"cu": "srscu0", "du": "srsdu2"},
    # {"cu": "srscu1", "du": "srsdu0"},
    # {"cu": "srscu1", "du": "srsdu1"},
    {"cu": "srscu1", "du": "srsdu2"}
]

class OnlineDBSCAN:
    """
    Online DBSCAN implementation for streaming data
    """
    def __init__(self, eps=0.5, min_samples=5, metric='euclidean'):
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.data_buffer = []
        self.label_buffer = []
        self.pair_buffer = []
        self.cluster_labels = []
        self.window_id = 0
        
    def add_window(self, window_data, window_label, pair_id):
        """Add a new window to the buffer"""
        # Flatten the window data to 1D vector
        flattened_window = window_data.flatten()
        
        self.data_buffer.append(flattened_window)
        self.label_buffer.append(window_label)
        self.pair_buffer.append(pair_id)
        self.window_id += 1
        
    def cluster_batch(self, batch_size=100):
        """Perform DBSCAN on a batch of windows"""
        if len(self.data_buffer) < batch_size:
            return None
            
        # Get batch data
        batch_data = np.array(self.data_buffer[-batch_size:])
        batch_labels = np.array(self.label_buffer[-batch_size:])
        batch_pairs = np.array(self.pair_buffer[-batch_size:])
        
        # Standardize data
        scaler = StandardScaler()
        batch_data_scaled = scaler.fit_transform(batch_data)
        
        # Apply DBSCAN
        dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples, metric=self.metric)
        cluster_labels = dbscan.fit_predict(batch_data_scaled)
        
        return {
            'window_ids': list(range(self.window_id - batch_size, self.window_id)),
            'cluster_labels': cluster_labels,
            'anomaly_labels': batch_labels,
            'pair_ids': batch_pairs,
            'data': batch_data_scaled
        }

def get_metric_suffix(col, comp_name):
    """Extract metric suffix from column name"""
    return col.replace(comp_name + "_", "")

def transform_to_pairwise(raw_df):
    """
    Transform raw O-RAN data to pairwise format (from FINAL_JVGAN.py)
    """
    long_format_rows = []
    columns = raw_df.columns.tolist()
    
    # Get component names
    du_names = ['srsdu0', 'srsdu1', 'srsdu2']
    cu_names = ['srscu0', 'srscu1']
    pci_names = ['PCI-1', 'PCI-2', 'PCI-3', 'PCI-4']
    node_cols = [col for col in columns if 'node' in col]
    
    for idx, raw_row in raw_df.iterrows():
        for i, pair in enumerate(CU_DU_PAIRS):
            new_row = {'Timestamp': raw_row['Timestamp'], 'pair_id': i}
            
            # CU metrics (target CU)
            for c in [col for col in columns if pair['cu'] in col and 'stress' not in col.lower()]:
                suffix = get_metric_suffix(c, pair['cu'])
                if c in raw_row.index:
                    new_row[f"cu_{suffix}"] = raw_row[c]
            
            # DU metrics (target DU)
            for c in [col for col in columns if pair['du'] in col and 'stress' not in col.lower()]:
                suffix = get_metric_suffix(c, pair['du'])
                if c in raw_row.index:
                    new_row[f"du_{suffix}"] = raw_row[c]
            
            # Other CUs (averaged)
            other_cu_names = [n for n in cu_names if n != pair['cu']]
            cad_metrics_to_avg = {}
            for c_name in other_cu_names:
                for c in [col for col in columns if c_name in col and 'stress' not in col.lower()]:
                    suffix = get_metric_suffix(c, c_name)
                    if c in raw_row.index:
                        cad_metrics_to_avg.setdefault(suffix, []).append(raw_row[c])
            
            for suffix, values in cad_metrics_to_avg.items():
                new_row[f"other_avg_cadvisor_{suffix}"] = np.mean(values) if values else 0
            
            # Other DUs (averaged)
            # Identify "Sibling" DUs (DUs that share the EXACT SAME CU as the current pair)
            sibling_pairs = [
                p for p in CU_DU_PAIRS 
                if p['cu'] == pair['cu'] and p['du'] != pair['du']
            ]
            
            other_du_names = [p['du'] for p in sibling_pairs]
            cad_metrics_to_avg = {}
            
            # Add topology feature: number of other DUs connected to same CU
            new_row['topology_num_other_dus_same_cu'] = len(sibling_pairs)
            
            for d_name in other_du_names:
                for c in [col for col in columns if d_name in col and 'stress' not in col.lower()]:
                    suffix = get_metric_suffix(c, d_name)
                    if c in raw_row.index:
                        cad_metrics_to_avg.setdefault(suffix, []).append(raw_row[c])
            
            for suffix, values in cad_metrics_to_avg.items():
                new_row[f"other_avg_cadvisor_{suffix}"] = np.mean(values) if values else 0
            
            # Metric Server metrics (averaged)
            other_pci_names = pci_names  # All PCIs
            ms_metrics_to_avg = {}
            for p_name in other_pci_names:
                for c in [col for col in columns if p_name in col]:
                    suffix = get_metric_suffix(c, p_name)
                    if c in raw_row.index:
                        ms_metrics_to_avg.setdefault(suffix, []).append(raw_row[c])
            
            for suffix, values in ms_metrics_to_avg.items():
                new_row[f"other_avg_ms_{suffix}"] = np.mean(values) if values else 0
            
            # Node context
            for c in node_cols:
                if c in raw_row.index:
                    new_row[f"other_avg_node_{c}"] = raw_row[c]
            
            # Labels & Stress
            cu_stress = raw_row.get(f"{pair['cu']}_stepStress", 0) if f"{pair['cu']}_stepStress" in raw_row.index else 0
            du_stress = raw_row.get(f"{pair['du']}_stepStress", 0) if f"{pair['du']}_stepStress" in raw_row.index else 0
            new_row['label_cu_stress'] = cu_stress
            new_row['label_du_stress'] = du_stress
            new_row['label_cu_stress_type'] = raw_row.get(f"{pair['cu']}_stressType", 0)
            new_row['label_du_stress_type'] = raw_row.get(f"{pair['du']}_stressType", 0)
            
            long_format_rows.append(new_row)
    
    result_df = pd.DataFrame(long_format_rows)
    result_df = result_df.fillna(0)
    return result_df

def load_and_preprocess(file_path, is_raw=True):
    """
    Load and preprocess data (from FINAL_JVGAN.py)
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
    
    # Include metadata
    meta_cols = ['Timestamp', 'pair_id'] + LABEL_COLS
    available_cols = [c for c in meta_cols if c in df.columns]
    metadata = df[available_cols].copy()
    
    pair_ids = df['pair_id']
    
    # Drop non-numeric columns for features
    X = df.drop(columns=LABEL_COLS + ["Timestamp", "pair_id"], errors="ignore")
    X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    
    # Apply diff to capture rate changes
    X = X.diff().fillna(0).clip(lower=0)
    
    return X, is_fault, metadata, pair_ids

def create_group_aware_sequences(data, labels, pair_ids, time_steps):
    """
    Create sequences ensuring they don't cross between different CU-DU pairs.
    (from FINAL_JVGAN.py)
    """
    X_seq, y_lab, pair_seq = [], [], []
    unique_pairs = pair_ids.unique()
    
    for pair in unique_pairs:
        mask = (pair_ids == pair)
        pair_data = data[mask].reset_index(drop=True)
        pair_labels = labels[mask].reset_index(drop=True).values
        
        if len(pair_data) > time_steps:
            for i in range(len(pair_data) - time_steps):
                X_seq.append(pair_data.iloc[i : i + time_steps].values)
                y_lab.append(pair_labels[i + time_steps - 1])
                pair_seq.append(pair)
                
    return np.array(X_seq), np.array(y_lab), np.array(pair_seq)

def visualize_clusters(cluster_result, title="DBSCAN Clustering Results", save_path=None):
    """
    Visualize clustering results using PCA
    """
    data = cluster_result['data']
    cluster_labels = cluster_result['cluster_labels']
    anomaly_labels = cluster_result['anomaly_labels']
    pair_ids = cluster_result['pair_ids']
    
    # Apply PCA for visualization
    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(data)
    
    # Create subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: DBSCAN clusters
    unique_clusters = np.unique(cluster_labels)
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_clusters)))
    
    for cluster_id, color in zip(unique_clusters, colors):
        if cluster_id == -1:  # Noise points
            mask = cluster_labels == cluster_id
            ax1.scatter(data_2d[mask, 0], data_2d[mask, 1], 
                       c='black', marker='x', s=50, alpha=0.7, label='Noise')
        else:
            mask = cluster_labels == cluster_id
            ax1.scatter(data_2d[mask, 0], data_2d[mask, 1], 
                       c=[color], s=50, alpha=0.7, label=f'Cluster {cluster_id}')
    
    ax1.set_title(f'{title} - DBSCAN Clusters')
    ax1.set_xlabel('First Principal Component')
    ax1.set_ylabel('Second Principal Component')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: True anomaly labels
    anomaly_colors = ['green' if label == 0 else 'red' for label in anomaly_labels]
    scatter = ax2.scatter(data_2d[:, 0], data_2d[:, 1], 
                         c=anomaly_colors, s=50, alpha=0.7)
    ax2.set_title(f'{title} - True Anomaly Labels')
    ax2.set_xlabel('First Principal Component')
    ax2.set_ylabel('Second Principal Component')
    
    # Create custom legend for anomalies
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='green', label='Normal'),
                      Patch(facecolor='red', label='Anomaly')]
    ax2.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: CU-DU Pair distribution
    unique_pairs = np.unique(pair_ids)
    pair_colors = plt.cm.tab10(np.linspace(0, 1, len(unique_pairs)))
    
    for pair_id, color in zip(unique_pairs, pair_colors):
        mask = pair_ids == pair_id
        ax3.scatter(data_2d[mask, 0], data_2d[mask, 1], 
                   c=[color], s=50, alpha=0.7, label=f'Pair {pair_id}')
    
    ax3.set_title(f'{title} - CU-DU Pairs')
    ax3.set_xlabel('First Principal Component')
    ax3.set_ylabel('Second Principal Component')
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Cluster vs True labels confusion
    confusion_data = []
    for i in range(len(cluster_labels)):
        confusion_data.append({
            'Cluster': 'Noise' if cluster_labels[i] == -1 else f'C{cluster_labels[i]}',
            'True_Label': 'Normal' if anomaly_labels[i] == 0 else 'Anomaly',
            'Count': 1
        })
    
    confusion_df = pd.DataFrame(confusion_data)
    confusion_pivot = confusion_df.groupby(['Cluster', 'True_Label']).sum().reset_index()
    confusion_matrix = confusion_pivot.pivot(index='Cluster', columns='True_Label', values='Count').fillna(0)
    
    sns.heatmap(confusion_matrix, annot=True, fmt='g', cmap='Blues', ax=ax4)
    ax4.set_title(f'{title} - Cluster vs True Labels')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
        plt.close()
    else:
        plt.show()

def tune_dbscan_parameters(data_sample, max_samples=1000):
    """
    Automatically tune DBSCAN parameters using k-distance graph
    """
    # Sample data for parameter tuning
    if len(data_sample) > max_samples:
        indices = np.random.choice(len(data_sample), max_samples, replace=False)
        sample = data_sample[indices]
    else:
        sample = data_sample
    
    # Flatten windows if needed
    if len(sample.shape) == 3:
        sample = sample.reshape(sample.shape[0], -1)
    
    # Standardize
    scaler = StandardScaler()
    sample_scaled = scaler.fit_transform(sample)
    
    # Calculate k-distance for k=4 (min_samples - 1)
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=4).fit(sample_scaled)
    distances, indices = nbrs.kneighbors(sample_scaled)
    
    # Sort distances to find the "knee" point
    k_distances = np.sort(distances[:, 3])  # 4th nearest neighbor
    
    # Find optimal eps as the point with maximum curvature
    # Simple approach: use 90th percentile of k-distances
    optimal_eps = np.percentile(k_distances, 90)
    
    print(f"Suggested DBSCAN parameters:")
    print(f"  eps: {optimal_eps:.3f}")
    print(f"  min_samples: 4")
    print(f"  k-distance range: [{k_distances.min():.3f}, {k_distances.max():.3f}]")
    
    return optimal_eps, 4

def analyze_clustering_quality(cluster_result):
    """
    Analyze the quality of clustering results
    """
    cluster_labels = cluster_result['cluster_labels']
    anomaly_labels = cluster_result['anomaly_labels']
    
    # Basic statistics
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = list(cluster_labels).count(-1)
    
    print(f"\n=== Clustering Quality Analysis ===")
    print(f"Number of clusters: {n_clusters}")
    print(f"Number of noise points: {n_noise}")
    print(f"Total points: {len(cluster_labels)}")
    
    # Cluster-wise anomaly distribution
    print(f"\n--- Cluster-wise Anomaly Distribution ---")
    unique_clusters = np.unique(cluster_labels)
    
    for cluster_id in unique_clusters:
        mask = cluster_labels == cluster_id
        cluster_anomalies = anomaly_labels[mask]
        n_total = len(cluster_anomalies)
        n_anomalies = np.sum(cluster_anomalies)
        n_normal = n_total - n_anomalies
        
        cluster_name = "Noise" if cluster_id == -1 else f"Cluster {cluster_id}"
        print(f"{cluster_name}: {n_total} points ({n_normal} normal, {n_anomalies} anomaly)")
        
        if n_total > 0:
            anomaly_rate = (n_anomalies / n_total) * 100
            print(f"  Anomaly rate: {anomaly_rate:.1f}%")

def main():
    """
    Main function to run online DBSCAN on pairwise windowed data
    """
    print("=== Online DBSCAN on Pairwise Windowed O-RAN Data ===\n")
    
    # Load and preprocess data
    print("Processing Normal Data...")
    X_train, y_train, train_meta, train_pairs = load_and_preprocess(RAW_TRAIN_FILE, is_raw=True)
    
    print("Processing Test Data...")
    X_test, y_test, test_meta, test_pairs = load_and_preprocess(RAW_TEST_FILE, is_raw=True)
    
    # Create windowed sequences
    print(f"\nCreating windowed sequences with TIME_STEPS={TIME_STEPS}...")
    X_train_seq, y_train_seq, pair_train_seq = create_group_aware_sequences(
        X_train, y_train, train_pairs, TIME_STEPS
    )
    X_test_seq, y_test_seq, pair_test_seq = create_group_aware_sequences(
        X_test, y_test, test_pairs, TIME_STEPS
    )
    
    print(f"Training windows: {len(X_train_seq)}")
    print(f"Test windows: {len(X_test_seq)}")
    
    # Tune DBSCAN parameters using training data
    print("\n=== Tuning DBSCAN Parameters ===")
    optimal_eps, optimal_min_samples = tune_dbscan_parameters(X_train_seq[:1000])  # Use sample for tuning
    
    # Initialize Online DBSCAN with tuned parameters
    online_dbscan = OnlineDBSCAN(eps=optimal_eps, min_samples=optimal_min_samples, metric='euclidean')
    
    # Process training data
    print("\n=== Processing Training Data with Online DBSCAN ===")
    for i in range(len(X_train_seq)):
        online_dbscan.add_window(X_train_seq[i], y_train_seq[i], pair_train_seq[i])
    
    # Cluster training data with smaller batch size
    batch_size = min(500, len(X_train_seq))  # Reduce for memory efficiency
    train_result = online_dbscan.cluster_batch(batch_size=batch_size)
    if train_result:
        print("Training data clustering completed!")
        analyze_clustering_quality(train_result)
        visualize_clusters(train_result, "Training Data", "training_clusters.png")
    
    # Reset for test data with same parameters
    online_dbscan_test = OnlineDBSCAN(eps=optimal_eps, min_samples=optimal_min_samples, metric='euclidean')
    
    # Process test data
    print("\n=== Processing Test Data with Online DBSCAN ===")
    for i in range(len(X_test_seq)):
        online_dbscan_test.add_window(X_test_seq[i], y_test_seq[i], pair_test_seq[i])
    
    # Cluster test data with smaller batch size
    batch_size = min(500, len(X_test_seq))  # Reduce for memory efficiency
    test_result = online_dbscan_test.cluster_batch(batch_size=batch_size)
    if test_result:
        print("Test data clustering completed!")
        analyze_clustering_quality(test_result)
        visualize_clusters(test_result, "Test Data", "test_clusters.png")
    
    # Compare training vs test clustering behavior
    print("\n=== Training vs Test Comparison ===")
    if train_result and test_result:
        train_anomaly_rate = np.mean(train_result['anomaly_labels']) * 100
        test_anomaly_rate = np.mean(test_result['anomaly_labels']) * 100
        
        train_clusters = len(set(train_result['cluster_labels'])) - (1 if -1 in train_result['cluster_labels'] else 0)
        test_clusters = len(set(test_result['cluster_labels'])) - (1 if -1 in test_result['cluster_labels'] else 0)
        
        print(f"Training anomaly rate: {train_anomaly_rate:.1f}%")
        print(f"Test anomaly rate: {test_anomaly_rate:.1f}%")
        print(f"Training clusters formed: {train_clusters}")
        print(f"Test clusters formed: {test_clusters}")

if __name__ == "__main__":
    main()
