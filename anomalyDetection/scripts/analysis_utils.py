"""
Utility functions for detailed anomaly detection analysis
Provides per-pair and per-fault confusion matrix generation
"""

import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns


def generate_per_pair_confusion_matrices(df_analysis, model_name="Model"):
    """
    Generate confusion matrices for each CU-DU pair separately
    
    Args:
        df_analysis: DataFrame with columns ['pair_id', 'Actual', 'Predicted']
        model_name: Name of the model for file naming
    
    Returns:
        dict: Dictionary of confusion matrices per pair
    """
    unique_pairs = df_analysis['pair_id'].unique()
    confusion_matrices = {}
    
    print("\n" + "="*70)
    print(f"PER-PAIR CONFUSION MATRICES ({model_name})")
    print("="*70)
    
    for pair in unique_pairs:
        subset = df_analysis[df_analysis['pair_id'] == pair]
        cm = confusion_matrix(subset['Actual'], subset['Predicted'], labels=[0, 1])
        confusion_matrices[pair] = cm
        
        print(f"\n>>> Pair: {pair}")
        print(f"    Total Samples: {len(subset)}")
        print(f"    Confusion Matrix:")
        print(f"                Predicted")
        print(f"               Normal  Anomaly")
        print(f"    Actual Normal   {cm[0,0]:6d}  {cm[0,1]:6d}")
        print(f"          Anomaly  {cm[1,0]:6d}  {cm[1,1]:6d}")
        
        # Calculate metrics
        tn, fp, fn, tp = cm.ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        print(f"    Metrics:")
        print(f"      - Recall (Sensitivity): {recall:.4f}")
        print(f"      - Precision: {precision:.4f}")
        print(f"      - F1 Score: {f1:.4f}")
        print(f"      - Specificity: {specificity:.4f}")
    
    # Visualize all pair confusion matrices
    num_pairs = len(unique_pairs)
    fig, axes = plt.subplots(1, num_pairs, figsize=(6*num_pairs, 5))
    if num_pairs == 1:
        axes = [axes]
    
    for idx, (pair, cm) in enumerate(confusion_matrices.items()):
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Anomaly'],
            yticklabels=['Normal', 'Anomaly'],
            ax=axes[idx],
            cbar=True
        )
        axes[idx].set_title(f"Pair: {pair}")
        axes[idx].set_ylabel("Actual")
        axes[idx].set_xlabel("Predicted")
    
    plt.tight_layout()
    filename = f"{model_name}_PerPair_ConfusionMatrices.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Saved: {filename}")
    
    # Save as CSV
    csv_filename = f"{model_name}_PerPair_ConfusionMatrices.csv"
    cm_data = []
    for pair, cm in confusion_matrices.items():
        tn, fp, fn, tp = cm.ravel()
        cm_data.append({
            'Pair': pair,
            'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
            'Recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'Precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
            'Specificity': tn / (tn + fp) if (tn + fp) > 0 else 0
        })
    pd.DataFrame(cm_data).to_csv(csv_filename, index=False)
    print(f"✓ Saved: {csv_filename}")
    
    return confusion_matrices


def generate_per_fault_confusion_matrices(df_analysis, model_name="Model"):
    """
    Generate confusion matrices for each fault type separately
    Fault types: 0=Normal, 1=CPU stress, 2=Memory stress, 3=Network packet loss
    
    Args:
        df_analysis: DataFrame with columns ['label_cu_stress_type', 'label_du_stress_type', 'Actual', 'Predicted']
        model_name: Name of the model for file naming
    
    Returns:
        dict: Dictionary of confusion matrices per fault type
    """
    stress_map = {
        0: 'Normal',
        1: 'CPU Stress',
        2: 'Memory Stress',
        3: 'Network Packet Loss'
    }
    
    confusion_matrices = {}
    
    print("\n" + "="*70)
    print(f"PER-FAULT TYPE CONFUSION MATRICES ({model_name})")
    print("="*70)
    
    # For each fault type, create a binary classification problem
    for fault_val, fault_name in stress_map.items():
        if fault_val == 0:
            # Normal samples (no stress)
            mask = (df_analysis['Actual'] == 0)
        else:
            # Samples with this specific fault type
            # A sample has this fault if either CU or DU has this stress type
            mask = ((df_analysis['label_cu_stress_type'] == fault_val) | 
                   (df_analysis['label_du_stress_type'] == fault_val))
        
        subset = df_analysis[mask]
        
        if len(subset) == 0:
            print(f"\n>>> {fault_name}: No samples found")
            continue
        
        # For binary classification: 1 if this fault type, 0 otherwise
        # Actual: already 0 (normal) or 1 (anomaly)
        # We're evaluating how well we detected THIS specific fault type
        cm = confusion_matrix(subset['Actual'], subset['Predicted'], labels=[0, 1])
        confusion_matrices[fault_name] = cm
        
        print(f"\n>>> Fault Type: {fault_name}")
        print(f"    Total Samples: {len(subset)}")
        print(f"    Confusion Matrix:")
        print(f"                Predicted")
        print(f"               Normal  Anomaly")
        print(f"    Actual Normal   {cm[0,0]:6d}  {cm[0,1]:6d}")
        print(f"          Anomaly  {cm[1,0]:6d}  {cm[1,1]:6d}")
        
        # Calculate metrics
        tn, fp, fn, tp = cm.ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        print(f"    Metrics:")
        print(f"      - Recall (Sensitivity): {recall:.4f}")
        print(f"      - Precision: {precision:.4f}")
        print(f"      - F1 Score: {f1:.4f}")
        print(f"      - Specificity: {specificity:.4f}")
    
    # Visualize all fault type confusion matrices
    num_faults = len(confusion_matrices)
    if num_faults == 0:
        print("\n⚠ No fault types found for visualization")
        return confusion_matrices
    
    fig, axes = plt.subplots(1, num_faults, figsize=(6*num_faults, 5))
    if num_faults == 1:
        axes = [axes]
    
    for idx, (fault_name, cm) in enumerate(confusion_matrices.items()):
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Oranges',
            xticklabels=['Normal', 'Anomaly'],
            yticklabels=['Normal', 'Anomaly'],
            ax=axes[idx],
            cbar=True
        )
        axes[idx].set_title(f"Fault: {fault_name}")
        axes[idx].set_ylabel("Actual")
        axes[idx].set_xlabel("Predicted")
    
    plt.tight_layout()
    filename = f"{model_name}_PerFault_ConfusionMatrices.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Saved: {filename}")
    
    # Save as CSV
    csv_filename = f"{model_name}_PerFault_ConfusionMatrices.csv"
    cm_data = []
    for fault_name, cm in confusion_matrices.items():
        tn, fp, fn, tp = cm.ravel()
        cm_data.append({
            'Fault_Type': fault_name,
            'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
            'Recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'Precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
            'Specificity': tn / (tn + fp) if (tn + fp) > 0 else 0
        })
    pd.DataFrame(cm_data).to_csv(csv_filename, index=False)
    print(f"✓ Saved: {csv_filename}")
    
    return confusion_matrices


def generate_combined_fault_pair_analysis(df_analysis, model_name="Model"):
    """
    Generate a comprehensive analysis showing performance for each fault type within each pair
    
    Args:
        df_analysis: DataFrame with all necessary columns
        model_name: Name of the model for file naming
    """
    stress_map = {
        1: 'CPU',
        2: 'Memory',
        3: 'Network'
    }
    
    print("\n" + "="*70)
    print(f"COMBINED PAIR × FAULT TYPE ANALYSIS ({model_name})")
    print("="*70)
    
    results = []
    
    for pair in df_analysis['pair_id'].unique():
        pair_subset = df_analysis[df_analysis['pair_id'] == pair]
        
        print(f"\n>>> Pair: {pair}")
        
        for fault_val, fault_name in stress_map.items():
            # Find samples with this fault type in this pair
            fault_mask = ((pair_subset['label_cu_stress_type'] == fault_val) | 
                         (pair_subset['label_du_stress_type'] == fault_val))
            
            fault_subset = pair_subset[fault_mask]
            
            if len(fault_subset) == 0:
                print(f"    {fault_name}: No samples")
                continue
            
            # Calculate detection rate for this fault in this pair
            total_samples = len(fault_subset)
            detected_samples = fault_subset['Predicted'].sum()
            detection_rate = detected_samples / total_samples if total_samples > 0 else 0
            
            print(f"    {fault_name}: {detected_samples}/{total_samples} detected ({detection_rate:.2%})")
            
            results.append({
                'Pair': pair,
                'Fault_Type': fault_name,
                'Total_Samples': total_samples,
                'Detected_Samples': detected_samples,
                'Detection_Rate': detection_rate
            })
    
    # Save results
    if results:
        results_df = pd.DataFrame(results)
        csv_filename = f"{model_name}_Pair_Fault_Analysis.csv"
        results_df.to_csv(csv_filename, index=False)
        print(f"\n✓ Saved: {csv_filename}")
        
        # Create heatmap visualization
        pivot_table = results_df.pivot(index='Pair', columns='Fault_Type', values='Detection_Rate')
        
        plt.figure(figsize=(10, 6))
        sns.heatmap(pivot_table, annot=True, fmt='.2%', cmap='RdYlGn', 
                   vmin=0, vmax=1, cbar_kws={'label': 'Detection Rate'})
        plt.title(f'Detection Rate by Pair and Fault Type ({model_name})')
        plt.ylabel('CU-DU Pair')
        plt.xlabel('Fault Type')
        plt.tight_layout()
        
        heatmap_filename = f"{model_name}_Pair_Fault_Heatmap.png"
        plt.savefig(heatmap_filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {heatmap_filename}")
    
    return results


def run_comprehensive_analysis(df_analysis, model_name="Model"):
    """
    Run all analysis functions in one call
    
    Args:
        df_analysis: DataFrame with required columns
        model_name: Name of the model for file naming
    """
    print("\n" + "="*70)
    print(f"RUNNING COMPREHENSIVE ANALYSIS FOR {model_name}")
    print("="*70)
    
    # Per-pair analysis
    pair_cms = generate_per_pair_confusion_matrices(df_analysis, model_name)
    
    # Per-fault analysis
    fault_cms = generate_per_fault_confusion_matrices(df_analysis, model_name)
    
    # Combined analysis
    combined_results = generate_combined_fault_pair_analysis(df_analysis, model_name)
    
    print("\n" + "="*70)
    print("COMPREHENSIVE ANALYSIS COMPLETE")
    print("="*70)
    
    return {
        'pair_cms': pair_cms,
        'fault_cms': fault_cms,
        'combined_results': combined_results
    }
