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

from models.expert_Context_AE import ExpertLSTMAutoEncoder
from scripts.analysis_utils import run_comprehensive_analysis



# ===============================
# ENV & CONFIG
# ===============================
load_dotenv()

TIME_STEPS = int(os.getenv("Context_TIME_STEP", 10))
DEVICE_STR = os.getenv("Context_DEVICE", "cuda")
DEVICE = DEVICE_STR if torch.cuda.is_available() else "cpu"

RAW_TRAIN_FILE = "dataset/normal_3cu4_4du4.csv"
RAW_TEST_FILE  = "dataset/test_3cu4_4du4_actual.csv"

CHECKPOINT_PATH = "checkpoints/Expert_Context_AE_best_model.pt"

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

# ===============================
# PAIRWISE TRANSFORMATION
# ===============================
print("Defining pairwise transformation function...")

def transform_to_pairwise(raw_df):
    print(f"Transforming {len(raw_df)} raw rows to pairwise format...")
    cols = raw_df.columns.tolist()
    node_cols = [c for c in cols if "node_" in c or "process_" in c]

    rows = []

    for idx, row in raw_df.iterrows():
        for pair in PAIRS:
            r = {
                "Timestamp": row.get("Timestamp", idx),
                "pair_id": f"{pair['cu']}_{pair['du']}",
            }

            # CU
            for c in cols:
                if pair["cu"] in c:
                    r[f"cu_{get_metric_suffix(c, pair['cu'])}"] = row[c]

            # DU
            for c in cols:
                if pair["du"] in c:
                    r[f"du_{get_metric_suffix(c, pair['du'])}"] = row[c]

            # PCI metrics
            for c in cols:
                if pair["pci"] in c:
                    r[f"ms_{get_metric_suffix(c, pair['pci'])}"] = row[c]

            # Node context
            for c in node_cols:
                r[f"node_{c}"] = row[c]

            # Labels
            r["label_cu_stress"] = row.get(f"{pair['cu']}_stepStress", 0)
            r["label_du_stress"] = row.get(f"{pair['du']}_stepStress", 0)
            r["label_cu_stress_type"] = row.get(f"{pair['cu']}_stressType", 0)
            r["label_du_stress_type"] = row.get(f"{pair['du']}_stressType", 0)

            rows.append(r)

    df = pd.DataFrame(rows).fillna(0)
    print(f"Pairwise transformation complete. Created {len(df)} rows with {len(df.columns)} features.")
    return df

# ===============================
# LOAD & PREPROCESS
# ===============================
print("Defining data loading and preprocessing functions...")

def load_and_preprocess(path):
    print(f"Loading data from {path}...")
    raw = pd.read_csv(path)
    print(f"Loaded raw data: {raw.shape[0]} rows, {raw.shape[1]} columns")

    df = transform_to_pairwise(raw)

    y = ((df["label_cu_stress"] > 0) | (df["label_du_stress"] > 0)).astype(int)
    meta = df[["Timestamp", "pair_id", "label_cu_stress_type", "label_du_stress_type"]]
    pair_ids = df["pair_id"]

    X = df.drop(columns=LABEL_COLS + ["Timestamp", "pair_id"], errors="ignore")
    X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], 0).fillna(0)
    X = X.diff().fillna(0).clip(lower=0)

    print(f"Preprocessing complete: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Positive labels: {y.sum()}, Negative labels: {len(y) - y.sum()}")

    return X, y, meta, pair_ids

# ===============================
# SEQUENCE CREATION
# ===============================
print("Defining sequence creation function...")

def create_sequences(X, y, pair_ids):
    print(f"Creating sequences with TIME_STEPS={TIME_STEPS}...")
    Xs, ys, ps = [], [], []

    for pair in pair_ids.unique():
        mask = pair_ids == pair
        Xp = X[mask].reset_index(drop=True)
        yp = y[mask].reset_index(drop=True)

        for i in range(len(Xp) - TIME_STEPS):
            Xs.append(Xp.iloc[i:i+TIME_STEPS].values)
            ys.append(yp.iloc[i+TIME_STEPS-1])
            ps.append(pair)

    X_seq = np.array(Xs)
    y_seq = np.array(ys)
    p_seq = np.array(ps)

    print(f"Sequence creation complete: {len(X_seq)} sequences, shape {X_seq.shape}")
    return X_seq, y_seq, p_seq


def main():
    print("="*60)
    print("STARTING RAW GMM + AE GATING ANOMALY DETECTION PIPELINE")
    print("="*60)

    # ===============================
    # LOAD DATA
    # ===============================
    print("\n1. LOADING AND PREPROCESSING DATA")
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
    # RAW-SPACE GMM (FN PRESERVING)
    # ===============================
    print("\n2. TRAINING RAW-SPACE GMM")
    print("-" * 40)

    print("Reshaping data for GMM...")
    X_train_gmm = X_train_normal.reshape(X_train_normal.shape[0], -1)
    X_test_gmm  = X_test_seq.reshape(X_test_seq.shape[0], -1)
    print(f"GMM training data shape: {X_train_gmm.shape}")

    print("Training Gaussian Mixture Model...")
    gmm = GaussianMixture(
        n_components=6,
        covariance_type="full",
        random_state=42
    )
    gmm.fit(X_train_gmm)
    print("GMM training complete.")

    print("Computing log-likelihood scores...")
    train_ll = gmm.score_samples(X_train_gmm)
    test_ll  = gmm.score_samples(X_test_gmm)

    GMM_THRESHOLD = np.percentile(train_ll, 1.0)
    y_pred_gmm = (test_ll < GMM_THRESHOLD).astype(int)

    print(".4f")
    print(f"GMM predictions: {y_pred_gmm.sum()} anomalies detected")

    # ===============================
    # LOAD OR TRAIN AE MODEL
    # ===============================
    print("\n3. LOADING/TRAINING AUTOENCODER MODEL")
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
    print("\n4. COMPUTING AE RECONSTRUCTION ERRORS")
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

    AE_THRESHOLD = np.percentile(ae_train_err, 99.0)
    y_pred_ae = (ae_test_err > AE_THRESHOLD).astype(int)

    print(".4f")
    print(f"AE predictions: {y_pred_ae.sum()} anomalies detected")

    # ===============================
    # FINAL GATING (NO FN SUPPRESSION)
    # ===============================
    print("\n5. APPLYING FINAL GATING LOGIC")
    print("-" * 40)

    print("Combining GMM and AE predictions with AND gating...")
    y_pred_final = ((y_pred_gmm == 1) & (y_pred_ae == 1)).astype(int)

    final_anomalies = y_pred_final.sum()
    print(f"Final predictions: {final_anomalies} anomalies detected")
    print(f"Gating logic: GMM AND AE (both must agree on anomaly)")

    # ===============================
    # EVALUATION
    # ===============================
    print("\n6. EVALUATION AND RESULTS")
    print("-" * 40)

    print("Generating classification report...")
    print("\nFINAL REPORT (Raw-GMM + AE Gating)")
    print(classification_report(y_test_seq, y_pred_final, digits=4))

    print("Computing confusion matrix...")
    cm = confusion_matrix(y_test_seq, y_pred_final)
    print("Confusion Matrix:\n", cm)

    # ===============================
    # SAVE RESULTS
    # ===============================
    print("\n7. SAVING RESULTS")
    print("-" * 40)

    print("Creating results DataFrame...")
    results = pd.DataFrame({
        "Actual": y_test_seq,
        "Predicted": y_pred_final,
        "GMM_LogLikelihood": test_ll,
        "AE_ReconError": ae_test_err
    })

    results_file = "RawGMM_AE_Gated_Results.csv"
    results.to_csv(results_file, index=False)
    print(f"Results saved to {results_file}")

    # ===============================
    # METADATA ALIGNMENT
    # ===============================
    print("\n8. METADATA ALIGNMENT")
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

    meta_file = "RawGMM_AE_Detailed_Analysis.csv"
    df_meta.to_csv(meta_file, index=False)
    print(f"Detailed analysis saved to {meta_file}")

    # ===============================
    # COMPREHENSIVE ANALYSIS
    # ===============================
    print("\n9. COMPREHENSIVE ANALYSIS")
    print("-" * 40)

    print("Running comprehensive analysis...")
    run_comprehensive_analysis(
        df_meta,
        model_name="RawGMM_AE_Gated"
    )
    print("Comprehensive analysis complete.")

    # ===============================
    # FINAL SUMMARY
    # ===============================
    print("\n" + "="*60)
    print("PIPELINE COMPLETE: RAW GMM + AE-INFORMED GATING")
    print("="*60)
    print(f"Training data: {RAW_TRAIN_FILE}")
    print(f"Test data: {RAW_TEST_FILE}")
    print(f"Time steps: {TIME_STEPS}")
    print(f"Device: {DEVICE}")
    print(f"Final anomalies detected: {final_anomalies}")
    print(f"Results saved to: {results_file}")
    print(f"Detailed analysis: {meta_file}")
    print("="*60)
    
if __name__ == "__main__":
    main()
