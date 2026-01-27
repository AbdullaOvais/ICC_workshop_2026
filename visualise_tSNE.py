import os

# --- CRITICAL FIX FOR OPENBLAS CRASH ---
# Limit the threads to prevent "Program is Terminated" error on high-core machines
os.environ["OPENBLAS_NUM_THREADS"] = "20"
os.environ["MKL_NUM_THREADS"] = "20"
os.environ["OMP_NUM_THREADS"] = "20"
# ---------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# ... rest of your imports

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D 
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler



# ===============================
# 1. Configuration
# ===============================
TRAIN_FILE = "anomalyDetection/dataset/normal_3cu4_4du4.csv"
TEST_FILE  = "anomalyDetection/dataset/test_3cu4_4du4_actual.csv"

STRESS_COLS = [
    'srsdu1_stressType', 'srsdu1_stepStress',
    'srsdu2_stressType', 'srsdu2_stepStress',
    'srsdu0_stressType', 'srsdu0_stepStress',
    'srscu0_stressType', 'srscu0_stepStress',
    'srscu1_stressType', 'srscu1_stepStress'
]

# ===============================
# 2. Helper: Identify Counter Metrics
# ===============================
def is_monotonic_counter(col_name):
    """
    Returns True ONLY for metrics that are useless/harmful even after differencing.
    (Specifically Uptime). Frame counters are kept.
    """
    col_lower = col_name.lower()
    
    # DROP Uptime: It becomes a constant 1.0 after differencing (useless noise)
    if "node_boot_time_seconds" in col_lower:
        return True
        
    return False

# ===============================
# 3. Smart Data Loading
# ===============================
def load_and_prep_data(file_path):
    print(f"\n--- Loading {file_path} ---")
    df = pd.read_csv(file_path)
    
    # A. Create Labels
    is_fault = (
        df[STRESS_COLS]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .any(axis=1)
        .astype(int)
    )
    
    # B. Define Base Columns to Drop
    cols_to_drop = STRESS_COLS + ["Timestamp"]
    
    # C. Find and Drop Useless Counters (Uptime)
    feature_cols = [c for c in df.columns if c not in cols_to_drop]
    useless_cols = [c for c in feature_cols if is_monotonic_counter(c)]
    
    if len(useless_cols) > 0:
        print(f"   -> Dropping {len(useless_cols)} useless columns (Uptime).")
        for col in useless_cols:
            print(f"      [DROP] {col}")
        cols_to_drop.extend(useless_cols)
    
    # D. Create Final Dataframe
    X = df.drop(columns=cols_to_drop, errors="ignore")
    
    # E. Differencing (Convert remaining counters to rates)
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    print(f"   -> Converting {X.shape[1]} metrics to Rates/Gauges via differencing...")
    X = X.diff().fillna(0).clip(lower=0)
    X = X.replace([np.inf, -np.inf], 0).fillna(0)
    
    print(f"   -> Final Feature Count: {X.shape[1]}")
    return X, is_fault

# Load Datasets
X_train, y_train = load_and_prep_data(TRAIN_FILE)
X_test, y_test   = load_and_prep_data(TEST_FILE)

# ===============================
# 4. Prepare for t-SNE
# ===============================
labels_train = np.zeros(len(X_train)) 
labels_test = np.where(y_test == 0, 1, 2)

X_combined = pd.concat([X_train, X_test], axis=0)
y_combined = np.concatenate([labels_train, labels_test])

print(f"Total Samples: {len(X_combined)}")
print("Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_combined)

# ===============================
# 5. Run t-SNE (Corrected)
# ===============================
print("Calculating t-SNE 2D Projection...")
# FIX: Removed 'n_iter' because it's default (1000) and causing errors in your env.
tsne_2d = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate=200, 
    init="pca",
    random_state=42,
    verbose=1
)
embedding_2d = tsne_2d.fit_transform(X_scaled)

print("\nCalculating t-SNE 3D Projection...")
tsne_3d = TSNE(
    n_components=3,
    perplexity=30,
    learning_rate=200,
    init="pca",
    random_state=42,
    verbose=1
)
embedding_3d = tsne_3d.fit_transform(X_scaled)

# ===============================
# 6. Generate Graphs
# ===============================
print("Generating Visualization...")
fig = plt.figure(figsize=(20, 9))

# 2D View
ax1 = fig.add_subplot(121)
ax1.set_title("2D View: t-SNE Projection", fontsize=14, fontweight='bold')
ax1.scatter(embedding_2d[y_combined==0, 0], embedding_2d[y_combined==0, 1], c='lime', alpha=0.15, s=5, label='Train Normal')
ax1.scatter(embedding_2d[y_combined==1, 0], embedding_2d[y_combined==1, 1], c='blue', alpha=0.15, s=5, label='Test Normal')
ax1.scatter(embedding_2d[y_combined==2, 0], embedding_2d[y_combined==2, 1], c='red', alpha=0.8, s=15, label='Test Anomaly')
ax1.legend(markerscale=3)
ax1.grid(True, alpha=0.2)
ax1.set_xlabel("t-SNE Dim 1")
ax1.set_ylabel("t-SNE Dim 2")

# 3D View
ax2 = fig.add_subplot(122, projection='3d')
ax2.set_title("3D View: t-SNE Projection", fontsize=14, fontweight='bold')
ax2.scatter(embedding_3d[y_combined==0, 0], embedding_3d[y_combined==0, 1], embedding_3d[y_combined==0, 2], c='lime', alpha=0.1, s=5)
ax2.scatter(embedding_3d[y_combined==1, 0], embedding_3d[y_combined==1, 1], embedding_3d[y_combined==1, 2], c='blue', alpha=0.1, s=5)
ax2.scatter(embedding_3d[y_combined==2, 0], embedding_3d[y_combined==2, 1], embedding_3d[y_combined==2, 2], c='red', alpha=0.8, s=15)
ax2.view_init(elev=20, azim=45)
ax2.set_xlabel("Dim 1")
ax2.set_ylabel("Dim 2")
ax2.set_zlabel("Dim 3")

plt.tight_layout()
output_filename = "TSNE_Visualization.png"
plt.savefig(output_filename, dpi=300)
print(f"✅ Graph saved to: {output_filename}")