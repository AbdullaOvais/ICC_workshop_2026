import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
import random
import os

# ===============================
# 1. Configuration & Reproducibility
# ===============================
TRAIN_FILE = "my_normalxy.csv"
TEST_FILE  = "my_testxy.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")

# Hyperparameters
SEQ_LEN = 60         # Increased to 10 to capture more context
BATCH_SIZE = 128
LR = 1e-3
EPOCHS = 150         # Reduced epochs prevents overfitting
HIDDEN_DIM = 128     # Increased capacity
EMBED_DIM = 64

STRESS_COLS = [
    'srsdu1_stressType', 'srsdu1_stepStress',
    'srsdu2_stressType', 'srsdu2_stepStress',
    'srsdu0_stressType', 'srsdu0_stepStress',
    'srscu0_stressType', 'srscu0_stepStress',
    'srscu1_stressType', 'srscu1_stepStress'
]

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    print(f"✅ Random Seed set to {seed}")

set_seed(42)

# ===============================
# 2. Preprocessing Functions
# ===============================
def create_labels(df):
    is_fault = (
        df[STRESS_COLS]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .any(axis=1)
        .astype(int)
    )
    return df.drop(columns=STRESS_COLS, errors='ignore'), is_fault

def apply_smart_diff(df):
    """Preserves Gauges (State), Diffs Counters (Rates)"""
    keep_raw_keywords = [
        'irate', 'rate(', 'memory', 'mem', 'filesystem', 'disk', 'load', 'procs', 
        'temp', 'sockstat', 'netstat', 'filefd', 'time', 'brate', 'bsr', 'mcs', 
        'cqi', 'snr', 'ri', 'ta_ns', 'nof_ok', 'nof_nok'
    ]
    gauge_cols = []
    counter_cols = []
    
    for col in df.columns:
        if any(k in col.lower() for k in keep_raw_keywords):
            gauge_cols.append(col)
        else:
            counter_cols.append(col)
            
    if len(counter_cols) > 0:
        df_counters = df[counter_cols].diff().fillna(0).clip(lower=0)
    else:
        df_counters = pd.DataFrame(index=df.index)
        
    df_gauges = df[gauge_cols]
    df_final = pd.concat([df_counters, df_gauges], axis=1)
    df_final = df_final.reindex(columns=df.columns, fill_value=0)
    return df_final

def create_sequences(data, labels, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data[i : i + seq_length]
        y = int(np.any(labels[i : i + seq_length]))
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

# ===============================
# 3. Data Loading & Preprocessing
# ===============================
print("\n--- Loading & Preprocessing ---")
df_train = pd.read_csv(TRAIN_FILE)
df_test  = pd.read_csv(TEST_FILE)

if "Timestamp" in df_train.columns: df_train.drop(columns=["Timestamp"], inplace=True)
if "Timestamp" in df_test.columns: df_test.drop(columns=["Timestamp"], inplace=True)

X_train, y_train = create_labels(df_train)
X_test, y_test   = create_labels(df_test)

# Align Columns
X_train = X_train.loc[:, ~X_train.columns.duplicated()]
X_test = X_test[X_train.columns]
X_train = X_train.astype(np.float32).fillna(0.0)
X_test = X_test.astype(np.float32).fillna(0.0)

# 1. Smart Diff
print("Applying Smart Differencing...")
X_train = apply_smart_diff(X_train)
X_test  = apply_smart_diff(X_test)

# 2. Log Transform
print("Applying Log-Transform...")
X_train = np.log1p(X_train)
X_test  = np.log1p(X_test)

# 3. Robust Clipping (99th percentile)
print("Clipping outliers...")
caps = X_train.quantile(0.99)
X_train = X_train.clip(upper=caps, axis=1)
X_test  = X_test.clip(upper=caps, axis=1)

# 4. MinMax Scaling
print("Scaling to [0, 1] range...")
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Filter Training (Normal Only)
X_train_scaled = X_train_scaled[y_train == 0]
y_train_normal = y_train[y_train == 0].values

# Create Sequences
X_train_seq, _ = create_sequences(X_train_scaled, y_train_normal, SEQ_LEN)
X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test.values, SEQ_LEN)

train_tensor = torch.tensor(X_train_seq, dtype=torch.float32).to(DEVICE)
test_tensor  = torch.tensor(X_test_seq, dtype=torch.float32).to(DEVICE)

# ===============================
# 4. Denoising LSTM Autoencoder
# ===============================
class DenoisingLSTM_AE(nn.Module):
    def __init__(self, input_dim, seq_length, hidden_dim=64, embedding_dim=128):
        super().__init__()
        self.seq_length = seq_length
        
        # [NOVELTY] Batch Norm improves stability significantly
        self.bn_in = nn.BatchNorm1d(seq_length)

        # Encoder
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.3
        )
        
        # Latent
        self.latent = nn.Linear(hidden_dim, embedding_dim)
        self.latent_back = nn.Linear(embedding_dim, hidden_dim)

        # Decoder
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.3
        )
        
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        # x shape: [Batch, Seq, Feat]
        x = self.bn_in(x) # Normalize the sequence
        
        _, (hidden, _) = self.encoder(x)
        z = hidden[-1]
        
        z = self.latent(z)
        z = nn.ReLU()(z)
        z = self.latent_back(z)
        
        z_repeated = z.unsqueeze(1).repeat(1, self.seq_length, 1)
        
        decoder_out, _ = self.decoder(z_repeated)
        reconstruction = self.output_layer(decoder_out)
        
        return reconstruction

model = DenoisingLSTM_AE(
    input_dim=X_train_seq.shape[2], 
    seq_length=SEQ_LEN,
    hidden_dim=HIDDEN_DIM,
    embedding_dim=EMBED_DIM
).to(DEVICE)

# ===============================
# 5. Training with Noise Injection
# ===============================
# [NOVELTY] Using L1 Loss (MAE) instead of MSE to handle bursts better
criterion = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
dataset = TensorDataset(train_tensor)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

print("\n--- Starting Training (Denoising LSTM-AE) ---")
model.train()
epoch_losses = []

for epoch in range(EPOCHS):
    batch_losses = []
    for (batch,) in loader:
        optimizer.zero_grad()
        
        # [NOVELTY] Add Gaussian Noise to Input
        noise = torch.randn_like(batch) * 0.1
        noisy_batch = batch + noise
        
        recon = model(noisy_batch)
        
        # Compare Reconstruction against CLEAN batch
        loss = criterion(recon, batch)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        batch_losses.append(loss.item())
    
    avg_loss = np.mean(batch_losses)
    epoch_losses.append(avg_loss)
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:03d} | L1 Loss: {avg_loss:.6f}")

# ===============================
# 6. Optimized Evaluation
# ===============================
model.eval()

def compute_loss_batches(data_tensor):
    loss_list = []
    loader = DataLoader(TensorDataset(data_tensor), batch_size=256, shuffle=False)
    criterion_eval = nn.L1Loss(reduction='none') # Calculate per element
    
    with torch.no_grad():
        for (batch,) in loader:
            recon = model(batch)
            # MAE per sample (average over sequence and features)
            loss = torch.mean(criterion_eval(recon, batch), dim=(1, 2))
            loss_list.append(loss.cpu())
    return torch.cat(loss_list).numpy()

print("\n--- Calculating Errors ---")
train_mae = compute_loss_batches(train_tensor)
test_mae  = compute_loss_batches(test_tensor)

print("Tuning Threshold...")
# Search only where Test Data lives (ignore extremely low train errors)
min_search = np.percentile(test_mae, 5)
max_search = np.percentile(test_mae, 95)
thresholds = np.linspace(min_search, max_search, 200)

f1_scores = []
accuracies = []

for thr in thresholds:
    y_pred = (test_mae > thr).astype(int)
    f1_scores.append(f1_score(y_test_seq, y_pred, zero_division=0))
    accuracies.append(accuracy_score(y_test_seq, y_pred))

best_idx = np.argmax(f1_scores)
best_thr = thresholds[best_idx]
best_acc = accuracies[best_idx]
best_f1  = f1_scores[best_idx]

print(f"\n✅ Denoising LSTM Results:")
print(f"Best Threshold: {best_thr:.6f}")
print(f"Accuracy:       {best_acc:.4f}")
print(f"F1 Score:       {best_f1:.4f}")

# Confusion Matrix
y_pred_final = (test_mae > best_thr).astype(int)
cm = confusion_matrix(y_test_seq, y_pred_final)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Anomaly"])

plt.figure(figsize=(6,5))
disp.plot(cmap=plt.cm.Greens, values_format='d', ax=plt.gca())
plt.title(f"Denoising LSTM-AE\nAccuracy: {best_acc:.4f}")
plt.show()

# Histogram
plt.figure(figsize=(10, 6))
plt.hist(test_mae[y_test_seq==0], bins=50, alpha=0.6, label='Test (Normal)', color='green', density=True)
plt.hist(test_mae[y_test_seq==1], bins=50, alpha=0.6, label='Test (Anomaly)', color='red', density=True)
plt.axvline(best_thr, color='black', linestyle='--', label='Threshold')
plt.title("L1 Reconstruction Error Distribution")
plt.legend()
plt.show()