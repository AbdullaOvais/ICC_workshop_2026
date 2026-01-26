"""
Enhanced Online DBSCAN Analysis - Multiple Parameter Settings

This script tests different DBSCAN parameters to show various clustering behaviors
and provides comprehensive analysis of the results.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import seaborn as sns

# Set environment variables for OpenBLAS
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['OMP_NUM_THREADS'] = '4'

# Import the main functions from our original script
sys.path.append('.')
from anomalyDetection.dataset.visualisation_dbscan import (
    load_and_preprocess, create_group_aware_sequences, 
    transform_to_pairwise, OnlineDBSCAN, TIME_STEPS, 
    RAW_TRAIN_FILE, RAW_TEST_FILE, CU_DU_PAIRS
)

def test_multiple_parameters():
    """
    Test DBSCAN with multiple parameter settings
    """
    print("=== Enhanced Online DBSCAN Analysis ===\n")
    
    # Load data
    print("Loading and preprocessing data...")
    X_train, y_train, train_meta, train_pairs = load_and_preprocess(RAW_TRAIN_FILE, is_raw=True)
    X_test, y_test, test_meta, test_pairs = load_and_preprocess(RAW_TEST_FILE, is_raw=True)
    
    # Create windowed sequences
    X_train_seq, y_train_seq, pair_train_seq = create_group_aware_sequences(
        X_train, y_train, train_pairs, TIME_STEPS
    )
    X_test_seq, y_test_seq, pair_test_seq = create_group_aware_sequences(
        X_test, y_test, test_pairs, TIME_STEPS
    )
    
    print(f"Training windows: {len(X_train_seq)}")
    print(f"Test windows: {len(X_test_seq)}")
    
    # Test different parameter combinations
    parameter_sets = [
        {'eps': 20.0, 'min_samples': 3, 'name': 'Fine'},
        {'eps': 50.0, 'min_samples': 4, 'name': 'Medium'},
        {'eps': 80.0, 'min_samples': 5, 'name': 'Coarse'}
    ]
    
    results = []
    batch_size = 1000  # Process more data for better clustering
    
    for params in parameter_sets:
        print(f"\n=== Testing {params['name']} Clustering (eps={params['eps']}, min_samples={params['min_samples']}) ===")
        
        # Test on training data
        train_dbscan = OnlineDBSCAN(eps=params['eps'], min_samples=params['min_samples'])
        for i in range(min(batch_size, len(X_train_seq))):
            train_dbscan.add_window(X_train_seq[i], y_train_seq[i], pair_train_seq[i])
        
        train_result = train_dbscan.cluster_batch(batch_size=min(batch_size, len(X_train_seq)))
        
        # Test on test data  
        test_dbscan = OnlineDBSCAN(eps=params['eps'], min_samples=params['min_samples'])
        for i in range(min(batch_size, len(X_test_seq))):
            test_dbscan.add_window(X_test_seq[i], y_test_seq[i], pair_test_seq[i])
            
        test_result = test_dbscan.cluster_batch(batch_size=min(batch_size, len(X_test_seq)))
        
        if train_result and test_result:
            # Analyze results
            train_clusters = len(set(train_result['cluster_labels'])) - (1 if -1 in train_result['cluster_labels'] else 0)
            test_clusters = len(set(test_result['cluster_labels'])) - (1 if -1 in test_result['cluster_labels'] else 0)
            train_noise = list(train_result['cluster_labels']).count(-1)
            test_noise = list(test_result['cluster_labels']).count(-1)
            train_anomaly_rate = np.mean(train_result['anomaly_labels']) * 100
            test_anomaly_rate = np.mean(test_result['anomaly_labels']) * 100
            
            result_summary = {
                'params': params,
                'train_clusters': train_clusters,
                'test_clusters': test_clusters,
                'train_noise': train_noise,
                'test_noise': test_noise,
                'train_anomaly_rate': train_anomaly_rate,
                'test_anomaly_rate': test_anomaly_rate,
                'train_result': train_result,
                'test_result': test_result
            }
            results.append(result_summary)
            
            print(f"Training: {train_clusters} clusters, {train_noise} noise points, {train_anomaly_rate:.1f}% anomalies")
            print(f"Test: {test_clusters} clusters, {test_noise} noise points, {test_anomaly_rate:.1f}% anomalies")
            
            # Create detailed visualizations
            create_detailed_visualization(result_summary)
    
    # Create comparison summary
    create_comparison_summary(results)
    
    return results

def create_detailed_visualization(result_summary):
    """
    Create detailed visualizations for a parameter setting
    """
    params = result_summary['params']
    train_result = result_summary['train_result']
    test_result = result_summary['test_result']
    
    # Create comprehensive plot
    fig = plt.figure(figsize=(20, 12))
    
    # Training data plots
    ax1 = plt.subplot(2, 4, 1)
    plot_cluster_scatter(train_result, ax1, f"Training - {params['name']} Clustering")
    
    ax2 = plt.subplot(2, 4, 2)
    plot_anomaly_scatter(train_result, ax2, f"Training - True Anomalies")
    
    ax3 = plt.subplot(2, 4, 3)
    plot_pair_scatter(train_result, ax3, f"Training - CU-DU Pairs")
    
    ax4 = plt.subplot(2, 4, 4)
    plot_cluster_anomaly_heatmap(train_result, ax4, "Training - Cluster vs Anomaly")
    
    # Test data plots
    ax5 = plt.subplot(2, 4, 5)
    plot_cluster_scatter(test_result, ax5, f"Test - {params['name']} Clustering")
    
    ax6 = plt.subplot(2, 4, 6)
    plot_anomaly_scatter(test_result, ax6, f"Test - True Anomalies")
    
    ax7 = plt.subplot(2, 4, 7)
    plot_pair_scatter(test_result, ax7, f"Test - CU-DU Pairs")
    
    ax8 = plt.subplot(2, 4, 8)
    plot_cluster_anomaly_heatmap(test_result, ax8, "Test - Cluster vs Anomaly")
    
    plt.tight_layout()
    filename = f"detailed_analysis_{params['name'].lower()}.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Detailed visualization saved: {filename}")

def plot_cluster_scatter(result, ax, title):
    """Plot clusters in PCA space"""
    data = result['data']
    cluster_labels = result['cluster_labels']
    
    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(data)
    
    unique_clusters = np.unique(cluster_labels)
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_clusters)))
    
    for cluster_id, color in zip(unique_clusters, colors):
        if cluster_id == -1:
            mask = cluster_labels == cluster_id
            ax.scatter(data_2d[mask, 0], data_2d[mask, 1], 
                      c='black', marker='x', s=20, alpha=0.7, label='Noise')
        else:
            mask = cluster_labels == cluster_id
            ax.scatter(data_2d[mask, 0], data_2d[mask, 1], 
                      c=[color], s=20, alpha=0.7, label=f'C{cluster_id}')
    
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('PC1', fontsize=9)
    ax.set_ylabel('PC2', fontsize=9)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)

def plot_anomaly_scatter(result, ax, title):
    """Plot true anomaly labels in PCA space"""
    data = result['data']
    anomaly_labels = result['anomaly_labels']
    
    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(data)
    
    normal_mask = anomaly_labels == 0
    anomaly_mask = anomaly_labels == 1
    
    ax.scatter(data_2d[normal_mask, 0], data_2d[normal_mask, 1], 
              c='green', s=20, alpha=0.7, label='Normal')
    ax.scatter(data_2d[anomaly_mask, 0], data_2d[anomaly_mask, 1], 
              c='red', s=20, alpha=0.7, label='Anomaly')
    
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('PC1', fontsize=9)
    ax.set_ylabel('PC2', fontsize=9)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)

def plot_pair_scatter(result, ax, title):
    """Plot CU-DU pairs in PCA space"""
    data = result['data']
    pair_ids = result['pair_ids']
    
    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(data)
    
    unique_pairs = np.unique(pair_ids)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_pairs)))
    
    for pair_id, color in zip(unique_pairs, colors):
        mask = pair_ids == pair_id
        ax.scatter(data_2d[mask, 0], data_2d[mask, 1], 
                  c=[color], s=20, alpha=0.7, label=f'P{pair_id}')
    
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('PC1', fontsize=9)
    ax.set_ylabel('PC2', fontsize=9)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)

def plot_cluster_anomaly_heatmap(result, ax, title):
    """Plot heatmap of cluster vs anomaly distribution"""
    cluster_labels = result['cluster_labels']
    anomaly_labels = result['anomaly_labels']
    
    # Create confusion matrix
    confusion_data = []
    for i in range(len(cluster_labels)):
        confusion_data.append({
            'Cluster': 'Noise' if cluster_labels[i] == -1 else f'C{cluster_labels[i]}',
            'Label': 'Normal' if anomaly_labels[i] == 0 else 'Anomaly',
            'Count': 1
        })
    
    confusion_df = pd.DataFrame(confusion_data)
    confusion_pivot = confusion_df.groupby(['Cluster', 'Label']).sum().reset_index()
    confusion_matrix = confusion_pivot.pivot(index='Cluster', columns='Label', values='Count').fillna(0)
    
    sns.heatmap(confusion_matrix, annot=True, fmt='g', cmap='Blues', ax=ax, cbar_kws={'shrink': 0.8})
    ax.set_title(title, fontsize=10)

def create_comparison_summary(results):
    """
    Create summary comparison of all parameter settings
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    param_names = [r['params']['name'] for r in results]
    
    # Plot 1: Number of clusters
    train_clusters = [r['train_clusters'] for r in results]
    test_clusters = [r['test_clusters'] for r in results]
    
    x = np.arange(len(param_names))
    width = 0.35
    
    ax1.bar(x - width/2, train_clusters, width, label='Training', alpha=0.8)
    ax1.bar(x + width/2, test_clusters, width, label='Test', alpha=0.8)
    ax1.set_title('Number of Clusters Formed')
    ax1.set_xlabel('Parameter Setting')
    ax1.set_ylabel('Number of Clusters')
    ax1.set_xticks(x)
    ax1.set_xticklabels(param_names)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Noise points
    train_noise = [r['train_noise'] for r in results]
    test_noise = [r['test_noise'] for r in results]
    
    ax2.bar(x - width/2, train_noise, width, label='Training', alpha=0.8)
    ax2.bar(x + width/2, test_noise, width, label='Test', alpha=0.8)
    ax2.set_title('Number of Noise Points')
    ax2.set_xlabel('Parameter Setting')
    ax2.set_ylabel('Number of Noise Points')
    ax2.set_xticks(x)
    ax2.set_xticklabels(param_names)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Anomaly rates
    train_anomaly_rates = [r['train_anomaly_rate'] for r in results]
    test_anomaly_rates = [r['test_anomaly_rate'] for r in results]
    
    ax3.bar(x - width/2, train_anomaly_rates, width, label='Training', alpha=0.8)
    ax3.bar(x + width/2, test_anomaly_rates, width, label='Test', alpha=0.8)
    ax3.set_title('Anomaly Rates in Data')
    ax3.set_xlabel('Parameter Setting')
    ax3.set_ylabel('Anomaly Rate (%)')
    ax3.set_xticks(x)
    ax3.set_xticklabels(param_names)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Parameter values
    eps_values = [r['params']['eps'] for r in results]
    min_samples_values = [r['params']['min_samples'] for r in results]
    
    ax4_twin = ax4.twinx()
    
    line1 = ax4.plot(param_names, eps_values, 'bo-', label='eps', linewidth=2, markersize=8)
    line2 = ax4_twin.plot(param_names, min_samples_values, 'ro-', label='min_samples', linewidth=2, markersize=8)
    
    ax4.set_title('Parameter Values')
    ax4.set_xlabel('Parameter Setting')
    ax4.set_ylabel('eps value', color='blue')
    ax4_twin.set_ylabel('min_samples value', color='red')
    ax4.tick_params(axis='y', labelcolor='blue')
    ax4_twin.tick_params(axis='y', labelcolor='red')
    ax4.grid(True, alpha=0.3)
    
    # Combine legends
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    plt.tight_layout()
    plt.savefig('parameter_comparison_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Parameter comparison summary saved: parameter_comparison_summary.png")

if __name__ == "__main__":
    results = test_multiple_parameters()
    print(f"\n=== Analysis Complete ===")
    print(f"Generated {len(results)} detailed analysis plots")
    print("Check the PNG files for comprehensive clustering analysis")