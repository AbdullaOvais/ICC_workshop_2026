import os
import numpy as np
import pandas as pd
import torch
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from dotenv import load_dotenv

from models.expert_Context_AE import ExpertLSTMAutoEncoder
from anomalyDetection.scripts.analysis_utils import run_comprehensive_analysis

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
def get_metric_suffix(col, pattern):
    return col.split(pattern)[-1].strip("_")

# ===============================
# PAIRWISE TRANSFORMATION
# ===============================
def transform_to_pairwise(raw_df):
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

    return pd.DataFrame(rows).fillna(0)

# ===============================
# LOAD & PREPROCESS
# ===============================
def load_and_preprocess(path):
    raw = pd.read_csv(path)
    df = transform_to_pairwise(raw)

    y = ((df["label_cu_stress"] > 0) | (df["label_du_stress"] > 0)).astype(int)
    meta = df[["Timestamp", "pair_id", "label_cu_stress_type", "label_du_stress_type"]]
    pair_ids = df["pair_id"]

    X = df.drop(columns=LABEL_COLS + ["Timestamp", "pair_id"], errors="ignore")
    X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], 0).fillna(0)
    X = X.diff().fillna(0).clip(lower=0)

    return X, y, meta, pair_ids

# ===============================
# SEQUENCE CREATION
# ===============================
def create_sequences(X, y, pair_ids):
    Xs, ys, ps = [], [], []

    for pair in pair_ids.unique():
        mask = pair_ids == pair
        Xp = X[mask].reset_index(drop=True)
        yp = y[mask].reset_index(drop=True)

        for i in range(len(Xp) - TIME_STEPS):
            Xs.append(Xp.iloc[i:i+TIME_STEPS].values)
            ys.append(yp.iloc[i+TIME_STEPS-1])
            ps.append(pair)

    return np.array(Xs), np.array(ys), np.array(ps)

# ===============================
# LOAD DATA
# ===============================
X_train_raw, y_train, train_meta, train_pairs = load_and_preprocess(RAW_TRAIN_FILE)
X_test_raw,  y_test,  test_meta,  test_pairs  = load_and_preprocess(RAW_TEST_FILE)

scaler = StandardScaler()
X_train_raw = scaler.fit_transform(X_train_raw)
X_test_raw  = scaler.transform(X_test_raw)

X_train_seq, y_train_seq, _ = create_sequences(
    pd.DataFrame(X_train_raw), y_train, train_pairs
)
X_test_seq, y_test_seq, test_seq_pairs = create_sequences(
    pd.DataFrame(X_test_raw), y_test, test_pairs
)

# Normal-only for training
X_train_normal = X_train_seq[y_train_seq == 0]

# ===============================
# RAW-SPACE GMM (FN PRESERVING)
# ===============================
X_train_gmm = X_train_normal.reshape(X_train_normal.shape[0], -1)
X_test_gmm  = X_test_seq.reshape(X_test_seq.shape[0], -1)

gmm = GaussianMixture(
    n_components=6,
    covariance_type="full",
    random_state=42
)
gmm.fit(X_train_gmm)

train_ll = gmm.score_samples(X_train_gmm)
test_ll  = gmm.score_samples(X_test_gmm)

GMM_THRESHOLD = np.percentile(train_ll, 1.0)
y_pred_gmm = (test_ll < GMM_THRESHOLD).astype(int)

# ===============================
# LOAD PRETRAINED AE
# ===============================
model = ExpertLSTMAutoEncoder(TIME_STEPS, X_train_seq.shape[2]).to(DEVICE)
ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

X_train_tensor = torch.tensor(X_train_normal, dtype=torch.float32).to(DEVICE)
X_test_tensor  = torch.tensor(X_test_seq, dtype=torch.float32).to(DEVICE)

# ===============================
# AE RECON ERROR (FP FILTER)
# ===============================
def recon_error(model, x, bs=128):
    errs = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            b = x[i:i+bs]
            r = model(b)
            e = torch.mean((b - r) ** 2, dim=(1,2))
            errs.append(e.cpu())
    return torch.cat(errs).numpy()

ae_train_err = recon_error(model, X_train_tensor)
ae_test_err  = recon_error(model, X_test_tensor)

AE_THRESHOLD = np.percentile(ae_train_err, 99.0)
y_pred_ae = (ae_test_err > AE_THRESHOLD).astype(int)

# ===============================
# FINAL GATING (NO FN SUPPRESSION)
# ===============================
y_pred_final = ((y_pred_gmm == 1) & (y_pred_ae == 1)).astype(int)

# ===============================
# EVALUATION
# ===============================
print("\nFINAL REPORT (Raw-GMM + AE Gating)")
print(classification_report(y_test_seq, y_pred_final, digits=4))

cm = confusion_matrix(y_test_seq, y_pred_final)
print("Confusion Matrix:\n", cm)

# ===============================
# SAVE RESULTS
# ===============================
results = pd.DataFrame({
    "Actual": y_test_seq,
    "Predicted": y_pred_final,
    "GMM_LogLikelihood": test_ll,
    "AE_ReconError": ae_test_err
})
results.to_csv("RawGMM_AE_Gated_Results.csv", index=False)

# ===============================
# METADATA ALIGNMENT
# ===============================
meta_rows = []
for pair in test_pairs.unique():
    m = test_meta[test_pairs == pair]
    if len(m) > TIME_STEPS:
        meta_rows.append(m.iloc[TIME_STEPS-1:-1])

df_meta = pd.concat(meta_rows).reset_index(drop=True)
df_meta = df_meta.iloc[:len(results)]

df_meta["Actual"] = y_test_seq[:len(df_meta)]
df_meta["Predicted"] = y_pred_final[:len(df_meta)]

df_meta.to_csv("RawGMM_AE_Detailed_Analysis.csv", index=False)

# ===============================
# COMPREHENSIVE ANALYSIS
# ===============================
run_comprehensive_analysis(
    df_meta,
    model_name="RawGMM_AE_Gated"
)

print("\nPIPELINE COMPLETE: RAW GMM + AE-INFORMED GATING")
