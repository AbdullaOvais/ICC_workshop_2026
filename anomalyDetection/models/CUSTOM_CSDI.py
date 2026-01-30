"""
Custom CSDI with LoRA Fine-tuning for Anomaly Detection
======================================================

This implementation provides a LoRA-based fine-tuning approach for CSDI models
to handle different missing value ranges without training separate models.

Instead of training 10 different models for missing value ranges (0-10%, 10-20%, etc.),
this approach trains one base model and fine-tunes it using LoRA adapters.

Reference: https://arxiv.org/pdf/2106.09685
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import yaml
from tqdm import tqdm
import pickle
import argparse
from typing import Dict, List, Tuple, Optional

# Add paths for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'CSDI'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'LoRA'))

from CSDI.main_model import CSDI_base
from CSDI.utils import train as csdi_train
import LoRA.loralib as lora


class LoRACSDIDataset(Dataset):
    """
    Dataset class for CSDI with custom missing value patterns using pairwise topology
    """
    
    @staticmethod
    def is_useless_counter(col_name):
        """
        Returns True ONLY for Uptime metrics.
        We keep Frame Counters (_nof_ok) because diff() converts them to Rates.
        """
        col_lower = col_name.lower()
        
        # This matches: "node_time_seconds... - node_boot_time_seconds..."
        # Diff() turns this into a constant 1.0, which is noise.
        if "node_boot_time_seconds" in col_lower:
            return True
            
        return False
    
    def __init__(self, 
                 data_path: str, 
                 seq_length: int = 100,
                 missing_ratio_range: Tuple[float, float] = (0.0, 1.0),
                 normalize: bool = True,
                 use_pairwise: bool = True):
        """
        Initialize dataset with pairwise topology support
        
        Args:
            data_path: Path to the CSV data file
            seq_length: Length of sequences to create
            missing_ratio_range: Tuple of (min_ratio, max_ratio) for missing values
            normalize: Whether to normalize the data
            use_pairwise: Whether to use pairwise topology transformation
        """
        self.data_path = data_path
        self.seq_length = seq_length
        self.missing_ratio_range = missing_ratio_range
        self.normalize = normalize
        self.use_pairwise = use_pairwise
        
        # Define pairwise topology (CU-DU pairs)
        self.pairs = [
            {'cu': 'srscu0', 'du': 'srsdu0', 'pci': 'PCI-1'},
            {'cu': 'srscu0', 'du': 'srsdu1', 'pci': 'PCI-2'},
            {'cu': 'srscu1', 'du': 'srsdu2', 'pci': 'PCI-3'}
        ]
        self.all_dus = ['srsdu0', 'srsdu1', 'srsdu2']
        self.all_pcis = ['PCI-1', 'PCI-2', 'PCI-3']
        
        # Load and preprocess data
        self.data, self.pair_ids = self._load_data()
        self.sequences = self._create_sequences()
        
    def _get_metric_suffix(self, col_name: str, pattern: str) -> str:
        """Extract base metric name (e.g., PCI-1_dl_brate -> dl_brate)"""
        return col_name.split(pattern)[-1].strip('_')
    
    def _transform_to_pairwise(self, raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Transform raw wide-format O-RAN data into pairwise long-format"""
        columns = raw_df.columns.tolist()
        node_cols = [c for c in columns if "node_" in c or "process_" in c]
        
        # Define all possible DUs and PCIs for consistent feature dimensions
        ALL_DUS = sorted(list(set(p['du'] for p in self.pairs)))
        ALL_PCIS = sorted(list(set(p['pci'] for p in self.pairs)))
        
        long_format_rows = []
        
        print(f"Transforming {len(raw_df)} rows to pairwise format...")
        for idx, raw_row in raw_df.iterrows():
            if idx % 500 == 0:
                print(f"  Processing row {idx}/{len(raw_df)}...")
            
            for pair in self.pairs:
                new_row = {
                    'Timestamp': raw_row.get('Timestamp', idx),
                    'pair_id': f"{pair['cu']}_{pair['du']}"
                }
                
                # CU SIDE (Pod + Node)
                cu_pod_cols = [c for c in columns if pair['cu'] in c]
                for c in cu_pod_cols:
                    if c in raw_row.index:
                        new_row[f"cu_cadvisor_{self._get_metric_suffix(c, pair['cu'])}"] = raw_row[c]
                for c in node_cols:
                    if c in raw_row.index:
                        new_row[f"cu_node_{c}"] = raw_row[c]
                
                # DU SIDE (Pod + Metric Server + Node)
                du_pod_cols = [c for c in columns if pair['du'] in c]
                for c in du_pod_cols:
                    if c in raw_row.index:
                        new_row[f"du_cadvisor_{self._get_metric_suffix(c, pair['du'])}"] = raw_row[c]
                
                pci_cols = [c for c in columns if pair['pci'] in c]
                for c in pci_cols:
                    if c in raw_row.index:
                        new_row[f"du_ms_{self._get_metric_suffix(c, pair['pci'])}"] = raw_row[c]
                
                for c in node_cols:
                    if c in raw_row.index:
                        new_row[f"du_node_{c}"] = raw_row[c]
                
                # --- C. TOPOLOGY-AWARE CONTEXT (Fine-Grained Averages) ---
                # Identify "Sibling" DUs (DUs that share the EXACT SAME CU as the current pair)
                sibling_pairs = [
                    p for p in self.pairs 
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
                        suffix = self._get_metric_suffix(c, d_name)
                        if c in raw_row.index:
                            cad_metrics_to_avg.setdefault(suffix, []).append(raw_row[c])
                
                # Collect all possible cAdvisor suffixes
                all_cad_suffixes = set()
                for d in ALL_DUS:
                    for c in [col for col in columns if d in col and 'stress' not in col.lower()]:
                        all_cad_suffixes.add(self._get_metric_suffix(c, d))
                for suffix in all_cad_suffixes:
                    values = cad_metrics_to_avg.get(suffix, [])
                    new_row[f"other_avg_cadvisor_{suffix}"] = np.mean(values) if values else 0
                
                # Average Metric Server metrics individually
                ms_metrics_to_avg = {}
                for p_name in other_pci_names:
                    for c in [col for col in columns if p_name in col]:
                        suffix = self._get_metric_suffix(c, p_name)
                        if c in raw_row.index:
                            ms_metrics_to_avg.setdefault(suffix, []).append(raw_row[c])
                
                # Collect all possible MS suffixes
                all_ms_suffixes = set()
                for p in ALL_PCIS:
                    for c in [col for col in columns if p in col]:
                        all_ms_suffixes.add(self._get_metric_suffix(c, p))
                for suffix in all_ms_suffixes:
                    values = ms_metrics_to_avg.get(suffix, [])
                    new_row[f"other_avg_ms_{suffix}"] = np.mean(values) if values else 0
                
                # Average Node context
                for c in node_cols:
                    if c in raw_row.index:
                        new_row[f"other_avg_node_{c}"] = raw_row[c]
                
                long_format_rows.append(new_row)
        
        result_df = pd.DataFrame(long_format_rows)
        result_df = result_df.fillna(0)
        
        return result_df.drop(columns=['Timestamp', 'pair_id'], errors='ignore'), result_df['pair_id']
    
    def _load_data(self) -> Tuple[np.ndarray, Optional[pd.Series]]:
        """Load and preprocess the CSV data with optional pairwise transformation"""
        print(f"Loading data from {self.data_path}...")
        raw_df = pd.read_csv(self.data_path)
        
        if self.use_pairwise:
            # Transform to pairwise format
            df, pair_ids = self._transform_to_pairwise(raw_df)
        else:
            # Use original format
            df = raw_df.copy()
            if 'Timestamp' in df.columns:
                df = df.drop('Timestamp', axis=1)
            pair_ids = None
        
        # Drop useless counter columns (Uptime metrics) to match inference preprocessing
        useless_cols = [c for c in df.columns if self.is_useless_counter(c)]
        if len(useless_cols) > 0:
            print(f"  -> Dropping {len(useless_cols)} useless columns (Uptime):")
            for c in useless_cols:
                print(f"     [DROP] {c}")
            df = df.drop(columns=useless_cols, errors='ignore')
        
        # Convert to numpy array
        data = df.select_dtypes(include=[np.number]).values.astype(np.float32)
        
        # Handle NaN and infinite values
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Apply diff to capture rate changes (like in Expert Context AE)
        if self.use_pairwise:
            data_df = pd.DataFrame(data)
            data = data_df.diff().fillna(0).clip(lower=0).values
        
        # Normalize if required
        if self.normalize:
            self.mean = np.mean(data, axis=0)
            self.std = np.std(data, axis=0) + 1e-6  # Add small epsilon to avoid division by zero
            data = (data - self.mean) / self.std
        
        print(f"Data loaded: {data.shape}")
        return data, pair_ids
    
    def _create_pair_aware_sequences(self, data: np.ndarray, pair_ids: pd.Series) -> List[Tuple[np.ndarray, str]]:
        """Create sequences ensuring they don't cross between different CU-DU pairs"""
        sequences = []
        unique_pairs = pair_ids.unique()
        
        print(f"Creating pair-aware sequences for {len(unique_pairs)} pairs...")
        
        # Process each CU-DU pair independently
        for pair in unique_pairs:
            mask = (pair_ids == pair)
            pair_data = data[mask]
            
            # Only create sequences if we have enough data points for this pair
            if len(pair_data) >= self.seq_length:
                # Create sliding windows WITHIN this pair only
                step_size = max(1, self.seq_length // 4)
                for i in range(0, len(pair_data) - self.seq_length + 1, step_size):
                    seq = pair_data[i:i + self.seq_length]
                    sequences.append((seq, pair))
                    
        print(f"Created {len(sequences)} pair-aware sequences")
        return sequences
    
    def _create_sequences(self) -> List[np.ndarray]:
        """Create sequences from the data (with optional pair awareness)"""
        if self.use_pairwise and self.pair_ids is not None:
            # Create pair-aware sequences
            pair_sequences = self._create_pair_aware_sequences(self.data, self.pair_ids)
            # Extract just the sequences for compatibility
            sequences = [seq for seq, _ in pair_sequences]
            # Store pair information for later use
            self.sequence_pairs = [pair for _, pair in pair_sequences]
        else:
            # Original sequence creation
            sequences = []
            n_samples, n_features = self.data.shape
            
            for i in range(0, n_samples - self.seq_length + 1, self.seq_length // 4):
                seq = self.data[i:i + self.seq_length]
                sequences.append(seq)
            
            self.sequence_pairs = None
        
        return sequences
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single item from the dataset"""
        sequence = self.sequences[idx]  # Shape: (seq_length, n_features)
        
        # Create missing mask based on the specified ratio range
        missing_ratio = np.random.uniform(self.missing_ratio_range[0], self.missing_ratio_range[1])
        mask = np.random.random(sequence.shape) > missing_ratio
        
        # Create observed values (masked sequence)
        observed_values = sequence * mask
        
        return {
            'observed_data': torch.FloatTensor(observed_values),
            'observed_mask': torch.FloatTensor(mask.astype(np.float32)),
            'gt_mask': torch.FloatTensor(np.ones_like(mask).astype(np.float32)),
            'timepoints': torch.arange(self.seq_length).float(),
            'target_mask': torch.FloatTensor((~mask).astype(np.float32)),  # What we want to predict
            'cut_length': torch.tensor([self.seq_length], dtype=torch.long),  # Add cut_length
            'hist_mask': torch.FloatTensor(mask.astype(np.float32))  # Add hist_mask (same as observed_mask for now)
        }


class LoRACSDI(nn.Module):
    """
    CSDI model with LoRA adapters for fine-tuning
    """
    def __init__(self, config: Dict, device: torch.device, lora_r: int = 16, lora_alpha: int = 32):
        """
        Initialize LoRA CSDI model
        
        Args:
            config: Model configuration
            device: Device to run the model on
            lora_r: LoRA rank
            lora_alpha: LoRA alpha parameter
        """
        super().__init__()
        self.device = device
        self.config = config
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        
        # Initialize base CSDI model
        self.base_model = CSDI_base(
            target_dim=config['target_dim'],
            config=config,
            device=device
        )
        
        # Apply LoRA to linear layers in the diffusion model
        self._apply_lora()
        
    def _apply_lora(self):
        """Apply LoRA to the model's linear layers"""
        # Replace linear layers in the diffusion model with LoRA layers
        self._replace_linear_with_lora(self.base_model.diffmodel)
        
        # Also apply to embedding layer if needed
        if hasattr(self.base_model, 'embed_layer'):
            self.base_model.embed_layer = lora.Embedding(
                self.base_model.embed_layer.num_embeddings,
                self.base_model.embed_layer.embedding_dim,
                r=self.lora_r,
                lora_alpha=self.lora_alpha
            )
            # Copy original weights
            self.base_model.embed_layer.weight.data = self.base_model.embed_layer.weight.data
    
    def _replace_linear_with_lora(self, module):
        """Recursively replace Linear layers with LoRA layers"""
        for name, child in module.named_children():
            if isinstance(child, nn.Linear):
                # Replace with LoRA linear layer
                lora_layer = lora.Linear(
                    child.in_features,
                    child.out_features,
                    r=self.lora_r,
                    lora_alpha=self.lora_alpha,
                    bias=child.bias is not None
                )
                # Copy original weights
                lora_layer.weight.data = child.weight.data.clone()
                if child.bias is not None:
                    lora_layer.bias.data = child.bias.data.clone()
                
                setattr(module, name, lora_layer)
            else:
                self._replace_linear_with_lora(child)
    
    def freeze_base_parameters(self):
        """Freeze all non-LoRA parameters"""
        for name, param in self.named_parameters():
            if 'lora_' not in name:
                param.requires_grad = False
    
    def unfreeze_all_parameters(self):
        """Unfreeze all parameters"""
        for param in self.parameters():
            param.requires_grad = True
    
    def forward(self, batch, is_train=1):
        """Forward pass through the model matching CSDI interface"""
        (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            _,
        ) = self.process_data(batch)
        
        if is_train == 0:
            cond_mask = gt_mask
        elif hasattr(self.base_model, 'target_strategy') and self.base_model.target_strategy != "random":
            cond_mask = self.get_hist_mask(
                observed_mask, for_pattern_mask=for_pattern_mask
            )
        else:
            cond_mask = self.get_randmask(observed_mask)

        side_info = self.get_side_info(observed_tp, cond_mask)

        loss_func = self.calc_loss if is_train == 1 else self.calc_loss_valid
        
        return loss_func(
            observed_data, cond_mask, observed_mask, side_info, is_train
        )
        
    def process_data(self, batch):
        """Process data to match CSDI interface requirements"""
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()
        # Handle cut_length - it might be a single tensor or per-batch
        cut_length = batch["cut_length"]
        if cut_length.dim() == 1 and len(cut_length) == 1:
            cut_length = cut_length.repeat(observed_data.shape[0])
        cut_length = cut_length.to(self.device).long()
        for_pattern_mask = batch["hist_mask"].to(self.device).float()

        # Permute dimensions to match CSDI expectations [batch, features, time]
        observed_data = observed_data.permute(0, 2, 1)
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        for_pattern_mask = for_pattern_mask.permute(0, 2, 1)

        return (
            observed_data,
            observed_mask,
            observed_tp,
            gt_mask,
            for_pattern_mask,
            cut_length,
        )
        
    def get_randmask(self, observed_mask):
        """Delegate to base model"""
        return self.base_model.get_randmask(observed_mask)
        
    def get_hist_mask(self, observed_mask, for_pattern_mask=None):
        """Delegate to base model"""
        return self.base_model.get_hist_mask(observed_mask, for_pattern_mask)
        
    def get_side_info(self, observed_tp, cond_mask):
        """Delegate to base model"""
        return self.base_model.get_side_info(observed_tp, cond_mask)
        
    def calc_loss(self, *args, **kwargs):
        """Delegate to base model"""
        return self.base_model.calc_loss(*args, **kwargs)
        
    def calc_loss_valid(self, *args, **kwargs):
        """Delegate to base model"""
        return self.base_model.calc_loss_valid(*args, **kwargs)
    
    def save_lora_weights(self, path: str):
        """Save only LoRA weights"""
        lora_state_dict = {}
        for name, param in self.named_parameters():
            if 'lora_' in name:
                lora_state_dict[name] = param.data
        torch.save(lora_state_dict, path)
    
    def load_lora_weights(self, path: str):
        """Load LoRA weights"""
        lora_state_dict = torch.load(path, map_location=self.device)
        
        # Load only LoRA parameters
        current_state = self.state_dict()
        for name, param in lora_state_dict.items():
            if name in current_state:
                current_state[name] = param
        
        self.load_state_dict(current_state, strict=False)


class CustomCSSDITrainer:
    """
    Trainer class for Custom CSDI with LoRA fine-tuning
    """
    def __init__(self, config: Dict, device: torch.device, patience: int = 5):
        """
        Initialize trainer
        
        Args:
            config: Training configuration
            device: Device to run training on
            patience: Patience for early stopping
        """
        self.config = config
        self.device = device
        self.patience = patience
        self.model = None
        self.multi_gpu = torch.cuda.device_count() > 1 if torch.cuda.is_available() else False
        print(f"Multi-GPU training: {self.multi_gpu}")
        
    def train_base_model(self, 
                        dataset: LoRACSDIDataset,
                        save_dir: str = "models/base_model",
                        missing_ratio_range: Tuple[float, float] = (0.0, 1.0)):
        """
        Train the base CSDI model on the full range of missing ratios
        
        Args:
            dataset: Training dataset
            save_dir: Directory to save the model
            missing_ratio_range: Range of missing ratios to train on
        """
        model_path = os.path.join(save_dir, "base_model.pth")
        best_model_path = os.path.join(save_dir, "best_base_model.pth")
        
        # Check if model already exists
        if os.path.exists(model_path):
            print(f"Loading existing base model from {model_path}")
            self.model = LoRACSDI(
                config=self.config,
                device=self.device,
                lora_r=self.config.get('lora_r', 16),
                lora_alpha=self.config.get('lora_alpha', 32)
            )
            state_dict = torch.load(model_path, map_location=self.device)
            
            # Handle both wrapped and unwrapped state dicts
            # If the saved model was wrapped with DataParallel, the keys have 'module.' prefix
            # Remove the prefix if it exists to match our unwrapped model
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    new_state_dict[k[7:]] = v  # Remove 'module.' prefix
                else:
                    new_state_dict[k] = v
            
            self.model.load_state_dict(new_state_dict)
            self.model.to(self.device)
            if self.multi_gpu:
                self.model = nn.DataParallel(self.model)
            print("Base model loaded successfully! Continuing training from epoch 0 with patience 5")
        else:
            print("Training base CSDI model...")
            
            # Create model
            self.model = LoRACSDI(
                config=self.config,
                device=self.device,
                lora_r=self.config.get('lora_r', 16),
                lora_alpha=self.config.get('lora_alpha', 32)
            )
            self.model.to(self.device)
            
            # Wrap model with DataParallel if multiple GPUs are available and requested
            if self.multi_gpu:
                print(f"Using DataParallel with {torch.cuda.device_count()} GPUs")
                self.model = torch.nn.DataParallel(self.model)
        
        # Create data loader
        dataset.missing_ratio_range = missing_ratio_range
        batch_size = min(self.config['train']['batch_size'], len(dataset))
        train_loader = DataLoader(
            dataset, 
            batch_size=batch_size,
            shuffle=True,
            drop_last=False  # Don't drop last batch to avoid empty loader
        )
        
        # Train the model
        optimizer = optim.Adam(
            self.model.parameters(), 
            lr=self.config['train']['lr'],
            weight_decay=1e-6
        )
        
        # Adaptive learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        os.makedirs(save_dir, exist_ok=True)
        
        best_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config['train']['epochs']):
            self.model.train()
            total_loss = 0
            
            with tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config['train']['epochs']}") as pbar:
                for batch_idx, batch in enumerate(pbar):
                    # Move batch to device
                    for key in batch:
                        batch[key] = batch[key].to(self.device)
                    
                    optimizer.zero_grad()
                    loss = self.model(batch)
                    loss.backward()
                    optimizer.step()
                    
                    total_loss += loss.item()
                    pbar.set_postfix({'Loss': loss.item()})
                    
                    if batch_idx >= self.config['train'].get('itr_per_epoch', float('inf')):
                        break
            
            avg_loss = total_loss / max(len(train_loader), 1)  # Prevent division by zero
            print(f"Epoch {epoch+1}, Average Loss: {avg_loss:.6f}")
            
            # Step scheduler
            scheduler.step(avg_loss)
            
            # Get model state for saving
            model_state = self.model.module.state_dict() if isinstance(self.model, nn.DataParallel) else self.model.state_dict()
            
            # Checkpointing every 5 epochs
            if (epoch + 1) % 5 == 0:
                checkpoint_path = os.path.join(save_dir, f"checkpoint_epoch_{epoch+1}.pth")
                torch.save(model_state, checkpoint_path)
                print(f"Checkpoint saved at epoch {epoch+1}")
            
            # Save best model
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                torch.save(model_state, best_model_path)
                print(f"New best model saved with loss: {best_loss:.6f}")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= self.patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        # Save final base model
        model_state = self.model.module.state_dict() if isinstance(self.model, nn.DataParallel) else self.model.state_dict()
        torch.save(model_state, model_path)
        print(f"Base model saved to {model_path}")
        
        return self.model
    
    def fine_tune_lora(self,
                      dataset: LoRACSDIDataset,
                      missing_ratio_range: Tuple[float, float],
                      save_dir: str = "models/lora_adapters",
                      base_model_path: str = None,
                      epochs: int = 50):
        """
        Fine-tune LoRA adapters for a specific missing ratio range
        
        Args:
            dataset: Training dataset
            missing_ratio_range: Specific range of missing ratios for fine-tuning
            save_dir: Directory to save LoRA adapters
            base_model_path: Path to the base model
            epochs: Number of fine-tuning epochs
        """
        ratio_name = f"{missing_ratio_range[0]:.1f}_{missing_ratio_range[1]:.1f}"
        lora_path = os.path.join(save_dir, f"lora_{ratio_name}.pth")
        best_lora_path = os.path.join(save_dir, f"best_lora_{ratio_name}.pth")
        
        # Check if LoRA adapter already exists
        if os.path.exists(lora_path):
            print(f"LoRA adapter for {missing_ratio_range} already exists at {lora_path}. Loading and continuing training from epoch 0 with patience 5")
            
            # Load existing LoRA adapter
            if self.model is None:
                if base_model_path is None:
                    raise ValueError("Either provide a trained model or base_model_path")
                
                # Load base model first
                self.model = LoRACSDI(
                    config=self.config,
                    device=self.device,
                    lora_r=self.config.get('lora_r', 16),
                    lora_alpha=self.config.get('lora_alpha', 32)
                )
                base_state = torch.load(base_model_path, map_location=self.device)
                
                # Handle both wrapped and unwrapped state dicts
                new_base_state = {}
                for k, v in base_state.items():
                    if k.startswith('module.'):
                        new_base_state[k[7:]] = v  # Remove 'module.' prefix
                    else:
                        new_base_state[k] = v
                
                self.model.load_state_dict(new_base_state)
            
            # Load LoRA weights
            self.model.load_lora_weights(lora_path)
            self.model.to(self.device)
            if self.multi_gpu:
                self.model = nn.DataParallel(self.model)
        else:
            print(f"Fine-tuning LoRA adapters for missing ratio range {missing_ratio_range}...")
            
            if self.model is None:
                if base_model_path is None:
                    raise ValueError("Either provide a trained model or base_model_path")
                
                # Load base model
                self.model = LoRACSDI(
                    config=self.config,
                    device=self.device,
                    lora_r=self.config.get('lora_r', 16),
                    lora_alpha=self.config.get('lora_alpha', 32)
                )
                state_dict = torch.load(base_model_path, map_location=self.device)
                
                # Handle both wrapped and unwrapped state dicts
                new_state_dict = {}
                for k, v in state_dict.items():
                    if k.startswith('module.'):
                        new_state_dict[k[7:]] = v  # Remove 'module.' prefix
                    else:
                        new_state_dict[k] = v
                
                self.model.load_state_dict(new_state_dict)
            
            if self.multi_gpu:
                self.model = nn.DataParallel(self.model)
            self.model.to(self.device)
        
        # Freeze base parameters, only train LoRA
        if isinstance(self.model, nn.DataParallel):
            self.model.module.freeze_base_parameters()
        else:
            self.model.freeze_base_parameters()
        
        # Set dataset missing ratio range
        dataset.missing_ratio_range = missing_ratio_range
        train_loader = DataLoader(
            dataset,
            batch_size=self.config['train']['batch_size'],
            shuffle=True,
            drop_last=True
        )
        
        # Optimizer only for LoRA parameters
        if isinstance(self.model, nn.DataParallel):
            lora_params = [p for n, p in self.model.module.named_parameters() if 'lora_' in n and p.requires_grad]
        else:
            lora_params = [p for n, p in self.model.named_parameters() if 'lora_' in n and p.requires_grad]
        optimizer = optim.Adam(lora_params, lr=self.config['train']['lr'] * 0.1)  # Lower LR for fine-tuning
        
        # Adaptive learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        os.makedirs(save_dir, exist_ok=True)
        
        best_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            if isinstance(self.model, nn.DataParallel):
                self.model.module.train()
            else:
                self.model.train()
            total_loss = 0
            
            with tqdm(train_loader, desc=f"LoRA Epoch {epoch+1}/{epochs}") as pbar:
                for batch_idx, batch in enumerate(pbar):
                    # Move batch to device
                    for key in batch:
                        batch[key] = batch[key].to(self.device)
                    
                    optimizer.zero_grad()
                    loss = self.model(batch)
                    loss.backward()
                    optimizer.step()
                    
                    total_loss += loss.item()
                    pbar.set_postfix({'Loss': loss.item()})
                    
                    if batch_idx >= self.config['train'].get('itr_per_epoch', 100):
                        break
            
            avg_loss = total_loss / len(train_loader)
            print(f"LoRA Epoch {epoch+1}, Average Loss: {avg_loss:.6f}")
            
            # Step scheduler
            scheduler.step(avg_loss)
            
            # Get model state for saving
            if isinstance(self.model, nn.DataParallel):
                model_state = self.model.module.state_dict()
            else:
                model_state = self.model.state_dict()
            
            # Checkpointing every 5 epochs
            if (epoch + 1) % 5 == 0:
                checkpoint_path = os.path.join(save_dir, f"checkpoint_lora_{ratio_name}_epoch_{epoch+1}.pth")
                torch.save(model_state, checkpoint_path)
                print(f"LoRA checkpoint saved at epoch {epoch+1}")
            
            # Save best LoRA
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                torch.save(model_state, best_lora_path)
                print(f"New best LoRA saved with loss: {best_loss:.6f}")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= self.patience:
                print(f"Early stopping LoRA at epoch {epoch+1}")
                break
        
        # Save final LoRA adapter
        if isinstance(self.model, nn.DataParallel):
            self.model.module.save_lora_weights(lora_path)
        else:
            self.model.save_lora_weights(lora_path)
        print(f"LoRA adapter saved to {lora_path}")
        
        return lora_path
    
    def train_multiple_lora_adapters(self,
                                   dataset: LoRACSDIDataset,
                                   missing_ratio_ranges: List[Tuple[float, float]] = None,
                                   save_dir: str = "models",
                                   base_epochs: int = 200,
                                   lora_epochs: int = 50):
        """
        Train base model and multiple LoRA adapters for different missing ratio ranges
        
        Args:
            dataset: Training dataset
            missing_ratio_ranges: List of missing ratio ranges for LoRA adapters
            save_dir: Directory to save models
            base_epochs: Epochs for base model training
            lora_epochs: Epochs for LoRA fine-tuning
        """
        if missing_ratio_ranges is None:
            # Default ranges: 0-10%, 10-20%, ..., 90-100%
            missing_ratio_ranges = [(i/10, (i+1)/10) for i in range(10)]
        
        # Train base model on full range
        base_model_dir = os.path.join(save_dir, "base_model")
        self.config['train']['epochs'] = base_epochs
        
        base_model = self.train_base_model(
            dataset=dataset,
            save_dir=base_model_dir,
            missing_ratio_range=(0.0, 1.0)
        )
        
        base_model_path = os.path.join(base_model_dir, "base_model.pth")
        
        # Fine-tune LoRA adapters for each range
        lora_dir = os.path.join(save_dir, "lora_adapters")
        
        for missing_range in missing_ratio_ranges:
            print(f"\n=== Fine-tuning for missing ratio range: {missing_range} ===")
            
            self.fine_tune_lora(
                dataset=dataset,
                missing_ratio_range=missing_range,
                save_dir=lora_dir,
                base_model_path=base_model_path,
                epochs=lora_epochs
            )
        
        print("\n=== Training completed! ===")
        print(f"Base model saved at: {base_model_path}")
        print(f"LoRA adapters saved at: {lora_dir}")
        
        return base_model_path, lora_dir


def load_config(config_path: str = None) -> Dict:
    """Load configuration from YAML file"""
    if config_path is None:
        # Look for config in the CSDI directory relative to this file
        csdi_config_path = os.path.join(os.path.dirname(__file__), '..', 'CSDI', 'config', 'base.yaml')
        config_path = os.path.abspath(csdi_config_path)
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train Custom CSDI with LoRA using Pairwise Normal Data')
    parser.add_argument('--data_path', type=str, 
                      default='dataset/normal_3cu4_4du4.csv',
                      help='Path to the training data CSV file')
    parser.add_argument('--config_path', type=str, 
                      default='CSDI/config/base.yaml',
                      help='Path to the configuration YAML file')
    parser.add_argument('--save_dir', type=str, 
                      default='models',
                      help='Directory to save trained models')
    parser.add_argument('--seq_length', type=int, default=100,
                      help='Sequence length for training')
    parser.add_argument('--lora_r', type=int, default=16,
                      help='LoRA rank parameter')
    parser.add_argument('--lora_alpha', type=int, default=32,
                      help='LoRA alpha parameter')
    parser.add_argument('--base_epochs', type=int, default=200,
                      help='Epochs for base model training')
    parser.add_argument('--lora_epochs', type=int, default=50,
                      help='Epochs for LoRA fine-tuning')
    parser.add_argument('--custom_ranges', type=str, default=None,
                      help='Custom missing ratio ranges as JSON string')
    parser.add_argument('--no_pairwise', action='store_true',
                      help='Disable pairwise topology transformation')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load configuration
    config = load_config(args.config_path)
    
    # Add custom parameters to config
    config['lora_r'] = args.lora_r
    config['lora_alpha'] = args.lora_alpha
    
    # Load dataset with pairwise topology
    dataset = LoRACSDIDataset(
        data_path=args.data_path,
        seq_length=args.seq_length,
        missing_ratio_range=(0.0, 1.0),
        normalize=True,
        use_pairwise=not args.no_pairwise
    )
    
    print(f"Using pairwise topology: {not args.no_pairwise}")
    if not args.no_pairwise:
        print("Training on pairwise normal data with CU-DU topology awareness")
        if hasattr(dataset, 'sequence_pairs') and dataset.sequence_pairs:
            unique_pairs = set(dataset.sequence_pairs)
            print(f"Found {len(unique_pairs)} unique CU-DU pairs: {unique_pairs}")
    
    # Determine target dimension from data
    sample = dataset[0]
    config['target_dim'] = sample['observed_data'].shape[-1]
    
    print(f"Dataset loaded: {len(dataset)} samples")
    print(f"Data shape: {sample['observed_data'].shape}")
    print(f"Target dimension: {config['target_dim']}")
    
    # Parse custom ranges if provided
    missing_ratio_ranges = None
    if args.custom_ranges:
        import json
        missing_ratio_ranges = json.loads(args.custom_ranges)
    
    # Initialize trainer
    trainer = CustomCSSDITrainer(config=config, device=device)
    
    # Train base model and LoRA adapters
    base_model_path, lora_dir = trainer.train_multiple_lora_adapters(
        dataset=dataset,
        missing_ratio_ranges=missing_ratio_ranges,
        save_dir=args.save_dir,
        base_epochs=args.base_epochs,
        lora_epochs=args.lora_epochs
    )
    
    print("\n=== Training Summary ===")
    print(f"Base model: {base_model_path}")
    print(f"LoRA adapters: {lora_dir}")
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
