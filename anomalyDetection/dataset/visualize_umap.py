import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D 
import umap
from sklearn.preprocessing import StandardScaler

# ===============================
# 1. Configuration
# ===============================
TRAIN_FILE = "normal_3cu4_4du4.csv"
TEST_FILE  = "test_3cu4_4du4_actual.csv"

# Columns to use for labeling (Fault vs Normal)
STRESS_COLS = [
    'srsdu1_stressType', 'srsdu1_stepStress',
    'srsdu2_stressType', 'srsdu2_stepStress',
    'srsdu0_stressType', 'srsdu0_stepStress',
    'srscu0_stressType', 'srscu0_stepStress',
    'srscu1_stressType', 'srscu1_stepStress'
]

# ===============================
# 2. Smart Data Loading
# ===============================
def load_and_prep_data(file_path):
    print(f"--- Loading {file_path} ---")
    df = pd.read_csv(file_path)
    
    # A. Create Labels (0 = Normal, 1 = Anomaly)
    is_fault = (
        df[STRESS_COLS]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .any(axis=1)
        .astype(int)
    )
    
    # B. Drop Non-Metric Columns
    # Remove labels and timestamp so UMAP sees only system performance metrics
    cols_to_drop = STRESS_COLS + ["Timestamp"]
    X = df.drop(columns=cols_to_drop, errors="ignore")
    
    # C. "Brute Force" Differencing (The Critical Fix)
    # 1. Convert to numeric to ensure no strings break the math
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    
    # 2. Apply Difference to EVERYTHING
    # - Cumulative Counters (e.g. _total) become RATES (stable).
    # - Irate/Gauges become ACCELERATION (stable).
    # This aligns the Train and Test distributions perfectly.
    print(f"   -> Converting all metrics to 'Rate of Change' (differencing)...")
    X = X.diff().fillna(0).clip(lower=0)

    # 3. Clean up any infinities created by diffing
    X = X.replace([np.inf, -np.inf], 0).fillna(0)
    
    return X, is_fault

# Load Datasets
X_train, y_train = load_and_prep_data(TRAIN_FILE)
X_test, y_test   = load_and_prep_data(TEST_FILE)

# ===============================
# 3. Prepare for UMAP
# ===============================
# Create coloring labels:
# 0 = Train Normal (Green)
# 1 = Test Normal (Blue)
# 2 = Test Anomaly (Red)
labels_train = np.zeros(len(X_train)) 
labels_test = np.where(y_test == 0, 1, 2)

# Combine datasets for scaling
X_combined = pd.concat([X_train, X_test], axis=0)
y_combined = np.concatenate([labels_train, labels_test])

print(f"Total Samples: {len(X_combined)}")
print("Scaling features (StandardScaler)...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_combined)

# ===============================
# 4. Run UMAP (Dimensionality Reduction)
# ===============================
print("1/2 Calculating UMAP 2D Projection...")
reducer_2d = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1, random_state=42)
embedding_2d = reducer_2d.fit_transform(X_scaled)

print("2/2 Calculating UMAP 3D Projection...")
reducer_3d = umap.UMAP(n_components=3, n_neighbors=30, min_dist=0.1, random_state=42)
embedding_3d = reducer_3d.fit_transform(X_scaled)

# ===============================
# 5. Generate Graphs
# ===============================
print("Generating Visualization...")
fig = plt.figure(figsize=(20, 9))

# --- LEFT PLOT: 2D View ---
ax1 = fig.add_subplot(121)
ax1.set_title("2D View: System State Manifold", fontsize=14, fontweight='bold')

# Plot Train Normal (Green) - The Baseline
ax1.scatter(embedding_2d[y_combined==0, 0], embedding_2d[y_combined==0, 1], 
            c='lime', alpha=0.15, s=5, label='Train Normal (Baseline)')

# Plot Test Normal (Blue) - Should overlap Green
ax1.scatter(embedding_2d[y_combined==1, 0], embedding_2d[y_combined==1, 1], 
            c='blue', alpha=0.15, s=5, label='Test Normal (Operation)')

# Plot Test Anomaly (Red) - Should separate
ax1.scatter(embedding_2d[y_combined==2, 0], embedding_2d[y_combined==2, 1], 
            c='red', alpha=0.8, s=15, label='Test Anomaly (Fault)')

ax1.legend(markerscale=3)
ax1.set_xlabel("Latent Dimension 1")
ax1.set_ylabel("Latent Dimension 2")
ax1.grid(True, alpha=0.2)

# --- RIGHT PLOT: 3D View ---
ax2 = fig.add_subplot(122, projection='3d')
ax2.set_title("3D View: Fault Separation", fontsize=14, fontweight='bold')

# Train Normal
ax2.scatter(embedding_3d[y_combined==0, 0], embedding_3d[y_combined==0, 1], embedding_3d[y_combined==0, 2],
            c='lime', alpha=0.1, s=5)
# Test Normal
ax2.scatter(embedding_3d[y_combined==1, 0], embedding_3d[y_combined==1, 1], embedding_3d[y_combined==1, 2],
            c='blue', alpha=0.1, s=5)
# Test Anomaly
ax2.scatter(embedding_3d[y_combined==2, 0], embedding_3d[y_combined==2, 1], embedding_3d[y_combined==2, 2],
            c='red', alpha=0.8, s=15)

ax2.set_xlabel("Dim 1")
ax2.set_ylabel("Dim 2")
ax2.set_zlabel("Dim 3")
ax2.view_init(elev=20, azim=45) # Better camera angle

plt.tight_layout()
output_filename = "UMAP_Visualization_Final.png"
plt.savefig(output_filename, dpi=300)
print(f"✅ Graph saved to: {output_filename}")
# plt.show() # Uncomment if running locally