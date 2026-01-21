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
from scripts.JVGAN import JointVAE
from scripts.Context_AE import LSTMAutoEncoder


from torch.utils.data import Dataset

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


def load_normal_data(base_dir, train_ratio=0.8, window_size=64):
    """Load and filter normal data from .npy files, returning train and val file indices."""
    file_indices = []
    for folder in ['7UE-Ping', '5UE', '1UE']:
        npy_path = os.path.join(base_dir, folder, f'windows_{window_size}.npy')
        txt_path = os.path.join(base_dir, folder, 'feature_columns.txt')
        if not os.path.exists(npy_path) or not os.path.exists(txt_path):
            print(f"Skipping {folder}: files not found")
            continue
        
        # Load with memory mapping
        windows = np.load(npy_path, mmap_mode='r')
        with open(txt_path, 'r') as f:
            cols = f.read().splitlines()
        
        anomaly_indices = [i for i, col in enumerate(cols) if 'anomaly' in col]
        if not anomaly_indices:
            print(f"No anomaly columns in {folder}, using all {len(windows)} windows")
            indices = list(range(len(windows)))
            file_indices.append((npy_path, indices))
            continue
        
        # Find clean indices
        clean_indices = []
        for i, w in enumerate(windows):
            if not np.any(w[:, anomaly_indices] == 1):
                clean_indices.append(i)
        print(f"{folder}: {len(clean_indices)} clean windows out of {len(windows)}")
        if clean_indices:
            file_indices.append((npy_path, clean_indices))
    
    # Split into train and val
    train_file_indices = []
    val_file_indices = []
    for path, indices in file_indices:
        split = int(len(indices) * train_ratio)
        train_indices = indices[:split]
        val_indices = indices[split:]
        if train_indices:
            train_file_indices.append((path, train_indices))
        if val_indices:
            val_file_indices.append((path, val_indices))
    
    return train_file_indices, val_file_indices


class NormalDataset(Dataset):
    def __init__(self, file_indices):
        self.file_indices = file_indices
        self.memmaps = {}
        for path, _ in file_indices:
            self.memmaps[path] = np.load(path, mmap_mode='r')
        # Compute cumulative lengths
        self.cum_lengths = []
        cum = 0
        for _, indices in file_indices:
            cum += len(indices)
            self.cum_lengths.append(cum)
    
    def __len__(self):
        return self.cum_lengths[-1] if self.cum_lengths else 0
    
    def __getitem__(self, idx):
        # Find which file
        file_idx = 0
        prev_cum = 0
        for i, cum in enumerate(self.cum_lengths):
            if idx < cum:
                file_idx = i
                break
            prev_cum = cum
        
        path, indices = self.file_indices[file_idx]
        local_idx = idx - prev_cum
        window_idx = indices[local_idx]
        window = self.memmaps[path][window_idx]
        # Replace nan with 0 (though should be imputed)
        window = np.nan_to_num(window, nan=0.0)
        return torch.tensor(window, dtype=torch.float32)


def train_and_eval_ae(train_file_indices, val_file_indices, params, num_epochs=50):
    """Train AE for num_epochs and return validation loss."""
    dataset_train = NormalDataset(train_file_indices)
    dataset_val = NormalDataset(val_file_indices)
    sample = dataset_train[0]
    seq_len, n_features = sample.shape
    
    model = LSTMAutoEncoder(seq_len=seq_len, n_features=n_features)
    model.to(device)
    lr = params.get('lr', 1e-3)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    dataloader_train = DataLoader(dataset_train, batch_size=params['batch_size'], shuffle=True)
    
    model.train()
    for epoch in range(num_epochs):
        for batch in dataloader_train:
            x = batch.to(device)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
    
    # Eval on val
    model.eval()
    val_loss = 0
    dataloader_val = DataLoader(dataset_val, batch_size=params['batch_size'], shuffle=False)
    with torch.no_grad():
        for batch in dataloader_val:
            x = batch.to(device)
            output = model(x)
            loss = criterion(output, x)
            val_loss += loss.item()
    val_loss /= len(dataloader_val)
    if np.isnan(val_loss):
        val_loss = float('inf')
    return val_loss


def train_context_ae(train_file_indices, val_file_indices, params, num_epochs=1000):
    """Train the Context Autoencoder with early stopping and checkpoints."""
    dataset_train = NormalDataset(train_file_indices)
    dataset_val = NormalDataset(val_file_indices)
    sample = dataset_train[0]
    seq_len, n_features = sample.shape
    
    model = LSTMAutoEncoder(seq_len=seq_len, n_features=n_features)
    
    # Check if best model exists
    os.makedirs('checkpoints', exist_ok=True)
    best_model_path = os.path.join('checkpoints', 'best_context_ae_model.pth')
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path))
        print("Loaded existing best model, continuing training.")
    
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])
    criterion = nn.MSELoss()
    
    # Adaptive learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    dataloader_train = DataLoader(dataset_train, batch_size=params['batch_size'], shuffle=True)
    dataloader_val = DataLoader(dataset_val, batch_size=params['batch_size'], shuffle=False)
    
    best_val_loss = float('inf')
    patience = 50
    patience_counter = 0
    
    train_losses = []
    val_losses = []
    lrs = []
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        for batch in dataloader_train:
            x = batch.to(device)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= len(dataloader_train)
        train_losses.append(epoch_loss)
        
        # Val
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in dataloader_val:
                x = batch.to(device)
                output = model(x)
                loss = criterion(output, x)
                val_loss += loss.item()
        val_loss /= len(dataloader_val)
        val_losses.append(val_loss)
        lrs.append(optimizer.param_groups[0]['lr'])
        
        print(f"AE Epoch {epoch+1}, Train Loss: {epoch_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {lrs[-1]:.6f}")
        
        # Step the scheduler
        scheduler.step(val_loss)
        
        # Checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), os.path.join('checkpoints', f'context_ae_checkpoint_epoch_{epoch+1}.pth'))
        
        # Best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping for AE")
                break
    
    # Plot losses
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('AE Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(lrs, label='Learning Rate')
    plt.xlabel('Epoch')
    plt.ylabel('LR')
    plt.title('AE Learning Rate Schedule')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('ae_training_insights.png')
    plt.show()
    
    return model


def train_jvgan(train_file_indices, val_file_indices, params, num_epochs=1000):
    """Train the Joint VAE GAN with early stopping and checkpoints."""
    dataset_train = NormalDataset(train_file_indices)
    dataset_val = NormalDataset(val_file_indices)
    sample = dataset_train[0]
    seq_len, n_features = sample.shape
    
    model = JointVAE(
        in_channels=1,
        latent_dim=128,
        categorical_dim=10,
        height=seq_len,
        width=n_features,
        hidden_dims=[32, 64, 128, 256]
    )
    
    # Check if best model exists
    os.makedirs('checkpoints', exist_ok=True)
    best_model_path = os.path.join('checkpoints', 'best_jvgan_model.pth')
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path))
        print("Loaded existing best JVGAN model, continuing training.")
    
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])
    
    # Adaptive learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    dataloader_train = DataLoader(dataset_train, batch_size=params['batch_size'], shuffle=True)
    dataloader_val = DataLoader(dataset_val, batch_size=params['batch_size'], shuffle=False)
    
    best_val_loss = float('inf')
    patience = 50
    patience_counter = 0
    batch_idx = 0
    
    train_losses = []
    val_losses = []
    lrs = []
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        for batch in dataloader_train:
            x = batch.to(device)
            x = x.unsqueeze(1)
            x_flat = x.view(x.size(0), -1, n_features)
            optimizer.zero_grad()
            results = model(x)
            loss = model.loss_function(*results, M_N=1.0, batch_idx=batch_idx)['loss']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            batch_idx += 1
        epoch_loss /= len(dataloader_train)
        train_losses.append(epoch_loss)
        
        # Val
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in dataloader_val:
                x = batch.to(device)
                x = x.unsqueeze(1)
                x_flat = x.view(x.size(0), -1, n_features)
                results = model(x)
                loss = model.loss_function(*results, M_N=1.0, batch_idx=batch_idx)['loss']
                val_loss += loss.item()
        val_loss /= len(dataloader_val)
        val_losses.append(val_loss)
        lrs.append(optimizer.param_groups[0]['lr'])
        
        print(f"JVGAN Epoch {epoch+1}, Train Loss: {epoch_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {lrs[-1]:.6f}")
        
        # Step the scheduler
        scheduler.step(val_loss)
        
        # Checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), os.path.join('checkpoints', f'jvgan_checkpoint_epoch_{epoch+1}.pth'))
        
        # Best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping for JVGAN")
                break
    
    # Plot losses
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('JVGAN Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(lrs, label='Learning Rate')
    plt.xlabel('Epoch')
    plt.ylabel('LR')
    plt.title('JVGAN Learning Rate Schedule')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('jvgan_training_insights.png')
    plt.show()
    
    return model


if __name__ == "__main__":
    base_dir = 'Baseline'
    train_file_indices, val_file_indices = load_normal_data(base_dir)
    if not train_file_indices or not val_file_indices:
        print("No data loaded.")
        exit()
    
    total_train = sum(len(indices) for _, indices in train_file_indices)
    total_val = sum(len(indices) for _, indices in val_file_indices)
    print(f"Total train windows: {total_train}, val windows: {total_val}")
    
    # Hyperparameter search for AE
    params_list = [
        {'batch_size': 32},
        {'batch_size': 64},
    ]
    best_params_ae = params_list[0].copy()  # Default
    best_loss_ae = float('inf')
    for params in params_list:
        loss = train_and_eval_ae(train_file_indices, val_file_indices, params)
        print(f"Params {params}, Val Loss: {loss:.4f}")
        if not np.isnan(loss) and loss < best_loss_ae:
            best_loss_ae = loss
            best_params_ae = params.copy()
    print(f"Best params for AE: {best_params_ae}")
    
    # Set fixed lr since using adaptive scheduler
    best_params_ae['lr'] = 1e-4
    
    # Train AE with best params
    print("Training Context Autoencoder...")
    ae_model = train_context_ae(train_file_indices, val_file_indices, best_params_ae)
    
    # For JVGAN, use same params or search
    best_params_gan = best_params_ae  # Or search separately
    print("Training JVGAN...")
    gan_model = train_jvgan(train_file_indices, val_file_indices, best_params_gan)



