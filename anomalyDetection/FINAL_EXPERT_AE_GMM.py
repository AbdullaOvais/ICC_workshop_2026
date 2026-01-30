import os
import numpy as np
import pandas as pd
import torch
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from dotenv import load_dotenv

from models.expert_Context_AE import ExpertLSTMAutoEncoder
from scripts.analysis_utils import run_comprehensive_analysis

# ===============================
# ENV & CONFIG
# ===============================
load_dotenv()

TIME_STEPS = int(os.getenv('Context_TIME_STEP', 10))
DEVICE_STR = os.getenv('Context_DEVICE', 'cuda')
DEVICE = DEVICE_STR if torch.cuda.is_available() else "cpu"

RAW_TRAIN_FILE = "dataset/normal_3cu4_4du4.csv"
RAW_TEST_FILE  = "dataset/test_3cu4_4du4_actual.csv"

CHECKPOINT_PATH = "checkpoints/Expert_Context_AE_best_model.pt"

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

print("Using device:", DEVICE)

# ===============================
#  Dataset Transformer (Pairwise Division)
# ===============================
def get_metric_suffix(col_name, pattern):
    """Extract base metric name (e.g., PCI-1_dl_brate -> dl_brate)"""
    return col_name.split(pattern)[-1].strip('_')

# ===============================
# Preprocessing & Sequence Creation (Pair-Aware)
# ===============================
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
    
    # Drop non-numeric and identity columns
    X = df.drop(columns=LABEL_COLS + ["Timestamp", "pair_id"], errors="ignore")
    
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

# ===============================
# MAIN EXECUTION FUNCTION
# ===============================
def main():
    # ===============================
    # LOAD DATA
    # ===============================
    print("\nLoading datasets...")

    X_train_raw, y_train, train_meta, train_pairs = load_and_preprocess(RAW_TRAIN_FILE, is_raw=True)
    X_test_raw,  y_test,  test_meta, test_pairs  = load_and_preprocess(RAW_TEST_FILE,  is_raw=True)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled  = scaler.transform(X_test_raw)
    
    X_train_df = pd.DataFrame(X_train_scaled, columns=X_train_raw.columns)
    X_test_df  = pd.DataFrame(X_test_scaled,  columns=X_test_raw.columns)
    
    X_train_df["pair_id"] = train_pairs.values
    X_test_df["pair_id"]  = test_pairs.values
    
    X_train_seq, y_train_seq, train_seq_pairs = create_group_aware_sequences(
        X_train_df.drop(columns=["pair_id"]), y_train, train_pairs, TIME_STEPS
    )
    X_test_seq, y_test_seq, test_seq_pairs = create_group_aware_sequences(
        X_test_df.drop(columns=["pair_id"]), y_test, test_pairs, TIME_STEPS
    )
    
    # Use ONLY normal sequences for GMM training
    X_train_normal = X_train_seq[y_train_seq == 0]
    
    X_train_tensor = torch.tensor(X_train_normal, dtype=torch.float32).to(DEVICE)
    X_test_tensor  = torch.tensor(X_test_seq,    dtype=torch.float32).to(DEVICE)
    
    print("Train normal shape:", X_train_tensor.shape)
    print("Test shape:", X_test_tensor.shape)
    
    # ===============================
    # LOAD OR TRAIN AUTOENCODER
    # ===============================
    def train_ae_model(model, X_train, X_val, epochs=200, patience=5, lr=1e-3):
        """
        Train AE model with early stopping, best model checkpointing, and adaptive learning rate
        """
        import torch.optim as optim
        from torch.optim.lr_scheduler import ReduceLROnPlateau
    
        optimizer = optim.Adam(model.parameters(), lr=lr)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=patience//2, verbose=True)
    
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
    
    print("\nLoading or training Expert Context AE...")
    
    model = ExpertLSTMAutoEncoder(TIME_STEPS, X_train_raw.shape[1]).to(DEVICE)
    
    if os.path.exists(CHECKPOINT_PATH):
        print(f"Loading existing AE model from {CHECKPOINT_PATH}")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        print(f"AE model not found at {CHECKPOINT_PATH}. Training new model...")
    
        # Prepare training data
        X_train_tensor = torch.tensor(X_train_normal, dtype=torch.float32).to(DEVICE)
    
        # Create validation set (10% of training data)
        val_size = max(1, len(X_train_tensor) // 10)
        X_train_split = X_train_tensor[:-val_size]
        X_val_split = X_train_tensor[-val_size:]
    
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
    
    print("Model ready.")
    
    # ===============================
    # EXTRACT LATENT REPRESENTATIONS
    # ===============================
    print("\nExtracting latent vectors...")
    
    def extract_latent_batched(model, x, batch_size=128):
        model.eval()
        latents = []
    
        with torch.no_grad():
            for i in range(0, x.shape[0], batch_size):
                batch = x[i:i+batch_size]
    
                # encoder forward
                enc_out, _ = model.encoder(batch)
    
                # take last timestep as latent
                z = enc_out[:, -1, :]   # shape: (batch, latent_dim)
    
                latents.append(z.cpu())
    
        return torch.cat(latents, dim=0).numpy()
    
    
    Z_train = extract_latent_batched(model, X_train_tensor, batch_size=128)
    Z_test  = extract_latent_batched(model, X_test_tensor, batch_size=128)
    
    
    print("Latent train shape:", Z_train.shape)
    print("Latent test shape :", Z_test.shape)
    
    # ===============================
    # TRAIN GMM ON NORMAL LATENT SPACE
    # ===============================
    print("\nTraining GMM on latent space...")
    
    gmm = GaussianMixture(
        n_components=4,
        covariance_type="full",
        random_state=42
    )
    
    gmm.fit(Z_train)
    
    print("GMM training completed.")
    
    # ===============================
    # LIKELIHOOD-BASED ANOMALY SCORING
    # ===============================
    train_ll = gmm.score_samples(Z_train)
    test_ll  = gmm.score_samples(Z_test)
    
    # Threshold from NORMAL data
    THRESHOLD = np.percentile(train_ll, 1)
    
    print("GMM likelihood threshold:", THRESHOLD)
    
    y_pred_gmm = (test_ll < THRESHOLD).astype(int)
    
    # ===============================
    # t-SNE VISUALIZATION (LATENT SPACE)
    # ===============================
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt
    
    N = 5000  # use subset for speed
    Z_vis = Z_test[:N]
    y_vis = y_test_seq[:N]
    
    tsne = TSNE(
        n_components=2,
        perplexity=30,      # try 5, 30, 50
        learning_rate=200, # try 50, 200, 500
        max_iter=2000,
        random_state=42
    )
    
    Z_2d = tsne.fit_transform(Z_vis)
    
    plt.figure(figsize=(8,6))
    plt.scatter(Z_2d[y_vis == 0, 0], Z_2d[y_vis == 0, 1],
                s=5, alpha=0.6, label="Normal")
    plt.scatter(Z_2d[y_vis == 1, 0], Z_2d[y_vis == 1, 1],
                s=8, alpha=0.8, label="Anomaly")
    
    plt.legend()
    plt.title("t-SNE on Latent Space (Expert Context AE + GMM)")
    plt.grid(alpha=0.3)
    plt.show()
    
    # ✅ SAVE
    plt.savefig("tsne_latent_space_p30_lr200.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()
    
    # ===============================
    # SHAP EXPLANATION (LATENT SPACE) – FIXED
    # ===============================
    import shap
    from sklearn.ensemble import RandomForestClassifier
    
    # Train surrogate classifier
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        random_state=42
    )
    
    clf.fit(Z_test, y_pred_gmm)
    
    explainer = shap.TreeExplainer(clf)
    
    # SHAP values
    shap_values = explainer.shap_values(Z_test[:1000])
    
    # 🔑 Handle binary vs single-output safely
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]   # anomaly class
    else:
        shap_vals = shap_values
    
    # Plot
    shap.summary_plot(
        shap_vals,
        Z_test[:1000],
        plot_type="bar",
        show=True
    )
    # ✅ SAVE
    plt.savefig("shap_latent_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()
    
    
    # ===============================
    # EVALUATION
    # ===============================
    print("\nGMM-based Classification Report:")
    print(classification_report(y_test_seq, y_pred_gmm, target_names=["Normal", "Anomaly"]))
    
    cm = confusion_matrix(y_test_seq, y_pred_gmm)
    print("Confusion Matrix:\n", cm)
    
    # ===============================
    # SAVE RESULTS new
    # ===============================
    
    from sklearn.metrics import classification_report
    import pandas as pd
    
    # Generate report as dict
    report_dict = classification_report(
        y_test_seq,
        y_pred_gmm,
        target_names=["Normal", "Anomaly"],
        output_dict=True
    )
    
    # Save as CSV
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv("GMM_Classification_Report.csv")
    
    # Save as TXT (readable format)
    with open("GMM_Classification_Report.txt", "w") as f:
        f.write(classification_report(
            y_test_seq,
            y_pred_gmm,
            target_names=["Normal", "Anomaly"]
        ))
    
    print("Classification report saved:")
    print(" - GMM_Classification_Report.csv")
    print(" - GMM_Classification_Report.txt")
    
    
    # ===============================
    # SAVE RESULTS
    # ===============================
    results = pd.DataFrame({
        "LogLikelihood": test_ll,
        "Actual": y_test_seq,
        "Predicted": y_pred_gmm
    })
    
    results.to_csv("GMM_Latent_Results.csv", index=False)
    
    print("\nResults saved to GMM_Latent_Results.csv")
    print("GMM-on-latent-space pipeline COMPLETE.")
    
    # ===============================
    # SAVE RESULTS new
    # ===============================
    
    import seaborn as sns
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_test_seq, y_pred_gmm)
    
    # Save CM as CSV
    cm_df = pd.DataFrame(
        cm,
        index=["Actual_Normal", "Actual_Anomaly"],
        columns=["Pred_Normal", "Pred_Anomaly"]
    )
    cm_df.to_csv("GMM_Confusion_Matrix.csv")
    
    # Plot & save CM image
    plt.figure(figsize=(6,5))
    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True
    )
    plt.title("GMM Confusion Matrix (Latent Space)")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    
    plt.savefig("GMM_Confusion_Matrix.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()
    
    print("Confusion matrix saved:")
    print(" - GMM_Confusion_Matrix.csv")
    print(" - GMM_Confusion_Matrix.png")
    
    # ===============================
    # ALIGN METADATA AND CREATE ANALYSIS DATAFRAME
    # ===============================
    print("\n" + "="*60)
    print("CREATING COMPREHENSIVE ANALYSIS DATAFRAME")
    print("="*60)
    
    # Align metadata to sequences
    aligned_meta_list = []
    unique_pairs = test_pairs.unique()
    
    for pair in unique_pairs:
        mask = (test_pairs == pair)
        p_meta = test_meta[mask]
        
        # Match the sequence creation logic
        if len(p_meta) > TIME_STEPS:
            sliced_meta = p_meta.iloc[TIME_STEPS-1 : -1].copy()
            aligned_meta_list.append(sliced_meta)
    
    df_analysis = pd.concat(aligned_meta_list).reset_index(drop=True)
    
    # Ensure alignment
    if len(df_analysis) != len(y_pred_gmm):
        print(f"WARNING: Alignment mismatch! Meta: {len(df_analysis)}, Preds: {len(y_pred_gmm)}")
        min_len = min(len(df_analysis), len(y_pred_gmm))
        df_analysis = df_analysis.iloc[:min_len]
        y_pred_gmm = y_pred_gmm[:min_len]
        y_test_seq = y_test_seq[:min_len]
        test_ll = test_ll[:min_len]
    
    # Add results to analysis dataframe
    df_analysis['Actual'] = y_test_seq
    df_analysis['Predicted'] = y_pred_gmm
    df_analysis['LogLikelihood'] = test_ll
    
    # Save detailed analysis
    df_analysis.to_csv("GMM_Expert_AE_Detailed_Analysis.csv", index=False)
    print("✓ Saved: GMM_Expert_AE_Detailed_Analysis.csv")
    
    # ===============================
    # COMPREHENSIVE PER-PAIR & PER-FAULT ANALYSIS
    # ===============================
    analysis_results = run_comprehensive_analysis(df_analysis, model_name="GMM_Expert_AE")
    
    print("\n" + "="*60)
    print("GMM-ON-LATENT-SPACE PIPELINE COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()