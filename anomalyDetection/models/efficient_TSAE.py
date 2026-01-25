"""
Efficient Temporal-Spatial Autoencoder (EfficientTSAE) for Anomaly Detection

This module implements a lightweight, efficient autoencoder architecture designed for
anomaly detection with improved computational efficiency compared to JVGAN while
maintaining high accuracy for detecting both short and long-duration anomalies.

Design Philosophy:
- Encoder-decoder architecture (required for MC Dropout support)
- Multi-scale temporal processing for both fast and slow anomaly detection
- Spatial dependency capture through efficient convolutional layers
- Reduced computational cost through depthwise separable convolutions and pooling
- High throughput via streamlined architecture

Key Improvements over JVGAN:
1. COMPUTATIONAL EFFICIENCY:
   - Uses depthwise separable convolutions (reduces parameters by ~9x per layer)
   - Single-pass multi-scale processing instead of separate forward passes
   - Efficient attention with reduced dimensionality
   
2. MULTI-SCALE TEMPORAL PROCESSING:
   - Captures short-interval variations (fast dynamics)
   - Captures long-interval variations (slow trends)
   - Hierarchical temporal encoding at multiple resolutions
   
3. SPATIAL DEPENDENCY CAPTURE:
   - Efficient convolutional encoder preserves spatial relationships
   - Channel attention for adaptive feature weighting
   - Skip connections preserve fine-grained spatial details

4. MC DROPOUT SUPPORT:
   - Standard encoder-decoder architecture enables Monte Carlo Dropout
   - Uncertainty estimation for more robust anomaly detection

Architecture:
- Multi-scale Input Processing: Parallel branches for different temporal scales
- Efficient Encoder: Depthwise separable convolutions + channel attention
- Latent Space: Compressed representation with variational component
- Efficient Decoder: Upsampling with skip connections
- Output: Reconstruction for anomaly scoring

Usage:
    model = EfficientTSAE(in_channels=1, height=64, width=64, dropout_rate=0.2)
    reconstruction = model(input_batch)
    anomaly_scores = model.compute_anomaly_score(test_data, n_mc_samples=100)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from typing import Optional, Dict, List, Tuple
from torch import Tensor


class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise Separable Convolution for computational efficiency.
    
    Reduces parameters and computation by factorizing a standard convolution into:
    1. Depthwise conv: Applies a single filter per input channel
    2. Pointwise conv: 1x1 conv to combine channels
    
    Parameter reduction: ~1/k² where k is kernel size (for k=3, ~9x reduction)
    """
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        """
        Initialize depthwise separable convolution.
        
        Args:
            in_channels (int): Number of input channels
            out_channels (int): Number of output channels
            kernel_size (int): Kernel size for depthwise conv
            stride (int): Stride for spatial downsampling
            padding (int): Padding to maintain spatial dimensions
        """
        super(DepthwiseSeparableConv, self).__init__()
        
        # Depthwise convolution: Each input channel filtered separately
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        
        # Pointwise convolution: Combine information across channels
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )
        
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.LeakyReLU(0.2, inplace=True)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.activation(x)


class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation style channel attention for adaptive feature weighting.
    
    Benefits for anomaly detection:
    - Automatically learns to emphasize channels with discriminative features
    - Suppresses noise channels that don't contribute to normal pattern reconstruction
    - Lightweight: Only adds ~2*(C/r)*C parameters where r is reduction ratio
    """
    
    def __init__(self, channels, reduction=4):
        """
        Initialize channel attention module.
        
        Args:
            channels (int): Number of input channels
            reduction (int): Reduction ratio for the bottleneck (default: 4)
        """
        super(ChannelAttention, self).__init__()
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Shared MLP for both pooled features
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        b, c, _, _ = x.size()
        
        # Average-pooled features
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        # Max-pooled features
        max_out = self.fc(self.max_pool(x).view(b, c))
        
        # Combine and apply sigmoid
        attention = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        
        return x * attention


class MultiScaleTemporalBlock(nn.Module):
    """
    Multi-scale temporal processing block for capturing patterns at different time scales.
    
    Problem addressed:
    - Short-interval anomalies (rapid spikes, sudden changes)
    - Long-interval anomalies (gradual drifts, slow trends)
    
    Solution:
    - Parallel branches with different receptive fields
    - Dilated convolutions for efficient long-range modeling
    - Concatenation preserves information from all scales
    """
    
    def __init__(self, channels):
        """
        Initialize multi-scale temporal block.
        
        Args:
            channels (int): Number of input channels (output is 2*channels)
        """
        super(MultiScaleTemporalBlock, self).__init__()
        
        # Short-term branch: Small kernel for local patterns
        self.short_branch = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels // 2),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Medium-term branch: Larger kernel for medium-range patterns
        self.medium_branch = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=5, padding=2),
            nn.BatchNorm2d(channels // 2),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Long-term branch: Dilated convolution for long-range patterns
        # Dilation=2 gives receptive field of 7 with kernel 3
        self.long_branch = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(channels // 2),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Global branch: Very long-range via pooling
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Conv2d(channels, channels // 2, kernel_size=1),
            nn.BatchNorm2d(channels // 2),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Fusion: Combine all scales
        self.fusion = nn.Conv2d(channels * 2, channels, kernel_size=1)
    
    def forward(self, x):
        h, w = x.size(2), x.size(3)
        
        short = self.short_branch(x)
        medium = self.medium_branch(x)
        long_term = self.long_branch(x)
        
        # Upsample global branch to match spatial dimensions
        global_feat = self.global_branch(x)
        global_feat = F.interpolate(global_feat, size=(h, w), mode='bilinear', align_corners=False)
        
        # Concatenate and fuse
        multi_scale = torch.cat([short, medium, long_term, global_feat], dim=1)
        return self.fusion(multi_scale)


class EfficientTSAE(nn.Module):
    """
    Efficient Temporal-Spatial Autoencoder for Anomaly Detection.
    
    This model is designed to:
    1. Be computationally efficient (faster than JVGAN)
    2. Capture multi-scale temporal patterns (short and long anomalies)
    3. Preserve spatial dependencies for accurate reconstruction
    4. Support MC Dropout for uncertainty estimation
    
    Architecture Highlights:
    - Depthwise separable convolutions reduce parameters by ~9x
    - Multi-scale temporal processing at encoder bottleneck
    - Channel attention for adaptive feature weighting
    - Skip connections for preserving fine details
    - Efficient latent space with optional variational component
    
    Attributes:
        encoder (nn.Sequential): Efficient CNN encoder
        multi_scale (MultiScaleTemporalBlock): Multi-scale temporal processing
        channel_attn (ChannelAttention): Channel-wise attention
        decoder (nn.Sequential): Upsampling decoder with skip connections
    """
    
    def __init__(self,
                 in_channels: int = 1,
                 height: int = 64,
                 width: int = 64,
                 latent_dim: int = 64,
                 hidden_dims: List[int] = None,
                 dropout_rate: float = 0.2,
                 use_variational: bool = False,
                 kl_weight: float = 0.001,
                 **kwargs) -> None:
        """
        Initialize the EfficientTSAE model.
        
        Args:
            in_channels (int): Number of input image channels (default: 1)
            height (int): Input image height (default: 64)
            width (int): Input image width (default: 64)
            latent_dim (int): Dimension of latent bottleneck (default: 64)
            hidden_dims (List[int]): Channel dimensions for encoder layers
            dropout_rate (float): Dropout probability for regularization and MC Dropout
            use_variational (bool): Whether to use VAE-style latent space (default: False)
            kl_weight (float): Weight for KL divergence loss in VAE mode (default: 0.001)
        """
        super(EfficientTSAE, self).__init__()
        
        self.height = height
        self.width = width
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.use_variational = use_variational
        self.kl_weight = kl_weight
        
        if hidden_dims is None:
            # Efficient channel progression (smaller than JVGAN)
            # ~50% fewer channels while maintaining representational capacity
            hidden_dims = [16, 32, 64, 128]
        
        self.hidden_dims = hidden_dims
        
        # =============================================================================
        # ENCODER: Efficient Feature Extraction
        # =============================================================================
        # Uses depthwise separable convolutions for efficiency
        # Progressive downsampling: 64 → 32 → 16 → 8 → 4
        
        encoder_layers = []
        prev_channels = in_channels
        
        for i, h_dim in enumerate(hidden_dims):
            if i == 0:
                # First layer: Regular conv to expand channels
                encoder_layers.append(nn.Sequential(
                    nn.Conv2d(prev_channels, h_dim, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(h_dim),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Dropout2d(dropout_rate)
                ))
            else:
                # Subsequent layers: Depthwise separable for efficiency
                encoder_layers.append(nn.Sequential(
                    DepthwiseSeparableConv(prev_channels, h_dim, stride=2),
                    nn.Dropout2d(dropout_rate)
                ))
            prev_channels = h_dim
        
        self.encoder = nn.ModuleList(encoder_layers)
        
        # =============================================================================
        # MULTI-SCALE TEMPORAL PROCESSING
        # =============================================================================
        # Captures patterns at multiple temporal scales for both
        # short-interval and long-interval anomaly detection
        self.multi_scale = MultiScaleTemporalBlock(hidden_dims[-1])
        
        # =============================================================================
        # CHANNEL ATTENTION
        # =============================================================================
        # Adaptively weights feature channels based on their importance
        self.channel_attn = ChannelAttention(hidden_dims[-1])
        
        # =============================================================================
        # LATENT SPACE
        # =============================================================================
        # Calculate flattened size after encoder
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, height, width)
            for enc in self.encoder:
                dummy = enc(dummy)
            self.encoder_output_shape = dummy.shape[1:]
            self.flattened_size = dummy.numel()
        
        # Latent projection
        self.fc_latent = nn.Linear(self.flattened_size, latent_dim)
        self.dropout = nn.Dropout(dropout_rate)
        
        # Optional variational component
        if use_variational:
            self.fc_mu = nn.Linear(self.flattened_size, latent_dim)
            self.fc_var = nn.Linear(self.flattened_size, latent_dim)
        
        # Project back from latent
        self.fc_decode = nn.Linear(latent_dim, self.flattened_size)
        
        # =============================================================================
        # DECODER: Efficient Upsampling with Skip Connections
        # =============================================================================
        # Mirror of encoder with upsampling
        
        decoder_layers = []
        reversed_dims = list(reversed(hidden_dims))
        
        for i in range(len(reversed_dims) - 1):
            # Skip connection adds channels from encoder
            in_dim = reversed_dims[i] * 2 if i > 0 else reversed_dims[i]
            out_dim = reversed_dims[i + 1]
            
            decoder_layers.append(nn.Sequential(
                nn.ConvTranspose2d(in_dim, out_dim, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(out_dim),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout2d(dropout_rate)
            ))
        
        # Final layer to output channels
        decoder_layers.append(nn.Sequential(
            nn.ConvTranspose2d(reversed_dims[-1] * 2, reversed_dims[-1], 
                              kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(reversed_dims[-1]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(reversed_dims[-1], in_channels, kernel_size=3, padding=1),
            nn.Tanh()
        ))
        
        self.decoder = nn.ModuleList(decoder_layers)
    
    def encode(self, x: Tensor) -> Tuple[List[Tensor], Tensor]:
        """
        Encode input through the encoder, returning skip connections and latent.
        
        Args:
            x (Tensor): Input tensor [B x C x H x W]
        
        Returns:
            Tuple[List[Tensor], Tensor]: Skip connections and latent representation
        """
        skip_connections = []
        
        # Pass through encoder layers, saving skip connections
        for i, enc in enumerate(self.encoder):
            x = enc(x)
            if i < len(self.encoder) - 1:
                skip_connections.append(x)
        
        # Multi-scale temporal processing
        x = self.multi_scale(x)
        
        # Channel attention
        x = self.channel_attn(x)
        
        # Flatten and project to latent space
        x_flat = x.view(x.size(0), -1)
        
        if self.use_variational:
            mu = self.fc_mu(x_flat)
            log_var = self.fc_var(x_flat)
            # Reparameterization trick
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            latent = mu + eps * std
            return skip_connections, latent, mu, log_var
        else:
            latent = self.fc_latent(x_flat)
            latent = self.dropout(latent)
            return skip_connections, latent
    
    def decode(self, latent: Tensor, skip_connections: List[Tensor]) -> Tensor:
        """
        Decode from latent representation using skip connections.
        
        Args:
            latent (Tensor): Latent representation [B x latent_dim]
            skip_connections (List[Tensor]): Skip connections from encoder
        
        Returns:
            Tensor: Reconstructed output [B x C x H x W]
        """
        # Project from latent and reshape
        x = self.fc_decode(latent)
        x = x.view(-1, *self.encoder_output_shape)
        
        # Reverse skip connections for decoder
        skip_connections = list(reversed(skip_connections))
        
        # Decode with skip connections
        for i, dec in enumerate(self.decoder):
            if i > 0 and i - 1 < len(skip_connections):
                # Concatenate skip connection
                skip = skip_connections[i - 1]
                # Handle size mismatch with interpolation
                if skip.size(2) != x.size(2) or skip.size(3) != x.size(3):
                    skip = F.interpolate(skip, size=(x.size(2), x.size(3)), 
                                        mode='bilinear', align_corners=False)
                x = torch.cat([x, skip], dim=1)
            x = dec(x)
        
        # Ensure output matches input dimensions
        x = F.interpolate(x, size=(self.height, self.width), 
                         mode='bilinear', align_corners=False)
        return x
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through the autoencoder.
        
        Args:
            x (Tensor): Input tensor [B x C x H x W]
        
        Returns:
            Tensor: Reconstructed output [B x C x H x W]
        """
        if self.use_variational:
            skip_connections, latent, mu, log_var = self.encode(x)
            return self.decode(latent, skip_connections), mu, log_var
        else:
            skip_connections, latent = self.encode(x)
            return self.decode(latent, skip_connections)
    
    def mc_dropout_forward(self, x: Tensor, num_samples: int = 100) -> Tensor:
        """
        Monte Carlo Dropout: Run model multiple times with dropout enabled
        for uncertainty estimation.
        
        This enables uncertainty quantification for anomaly detection:
        - Normal samples: Low variance across MC samples
        - Anomalies: High variance (model is uncertain about unusual patterns)
        
        Args:
            x (Tensor): Input tensor [B x C x H x W]
            num_samples (int): Number of forward passes
        
        Returns:
            Tensor: Stacked predictions [num_samples x B x C x H x W]
        """
        self.train()  # Keep dropout enabled
        predictions = []
        
        with torch.no_grad():
            for _ in range(num_samples):
                if self.use_variational:
                    pred, _, _ = self.forward(x)
                else:
                    pred = self.forward(x)
                predictions.append(pred)
        
        self.eval()
        return torch.stack(predictions)
    
    def compute_anomaly_score(self,
                              data: Tensor,
                              device: Optional[str] = None,
                              n_mc_samples: int = 100) -> Dict[str, Tensor]:
        """
        Compute anomaly scores using reconstruction error and uncertainty.
        
        Combines two signals:
        1. Reconstruction error: Anomalies are poorly reconstructed
        2. Uncertainty: Model is uncertain about anomalous patterns
        
        Args:
            data (Tensor): Input tensor [B x C x H x W]
            device (Optional[str]): Device to run on
            n_mc_samples (int): Number of MC samples for uncertainty
        
        Returns:
            Dict[str, Tensor]: Dictionary containing:
                - 'reconstruction_error': Per-sample MSE [B]
                - 'uncertainty': Per-sample uncertainty [B]
                - 'anomaly_score': Combined score [B]
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.to(device)
        data = data.to(device)
        
        # Get MC samples
        predictions = self.mc_dropout_forward(data, n_mc_samples)
        
        # Mean and std of predictions
        pred_mean = predictions.mean(dim=0)
        pred_std = predictions.std(dim=0)
        
        # Reconstruction error (MSE)
        recon_error = F.mse_loss(pred_mean, data, reduction='none').mean(dim=[1, 2, 3])
        
        # Uncertainty (mean std per sample)
        uncertainty = pred_std.mean(dim=[1, 2, 3])
        
        # Combined anomaly score
        anomaly_score = recon_error + uncertainty
        
        # Handle NaNs
        if torch.isnan(anomaly_score).any():
            anomaly_score = torch.nan_to_num(anomaly_score, nan=0.0)
            recon_error = torch.nan_to_num(recon_error, nan=0.0)
            uncertainty = torch.nan_to_num(uncertainty, nan=0.0)
        
        return {
            'reconstruction_error': recon_error,
            'uncertainty': uncertainty,
            'anomaly_score': anomaly_score
        }
    
    def fit(self,
            train_loader,
            val_loader=None,
            epochs: int = 100,
            lr: float = 1e-3,
            device: Optional[str] = None,
            save_path: Optional[str] = None,
            save_best: bool = True,
            verbose: bool = True) -> Dict[str, list]:
        """
        Train the EfficientTSAE model.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: Optional DataLoader for validation data
            epochs (int): Number of training epochs
            lr (float): Learning rate
            device (Optional[str]): Device to train on
            save_path (Optional[str]): Path to save the best model
            save_best (bool): If True, save model with best validation loss
            verbose (bool): If True, print training progress
        
        Returns:
            Dict[str, list]: Training history
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        
        history = {
            'train_loss': [],
            'val_loss': []
        }
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Training phase
            self.train()
            train_loss = 0.0
            
            for batch_idx, (data, _) in enumerate(train_loader):
                data = data.to(device)
                optimizer.zero_grad()
                
                if self.use_variational:
                    recon, mu, log_var = self.forward(data)
                    # VAE loss: MSE + KL divergence
                    recon_loss = F.mse_loss(recon, data, reduction='mean')
                    kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
                    loss = recon_loss + self.kl_weight * kl_loss
                else:
                    recon = self.forward(data)
                    loss = F.mse_loss(recon, data, reduction='mean')
                
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            history['train_loss'].append(train_loss)
            
            # Validation phase
            if val_loader is not None:
                val_loss = self.evaluate(val_loader, device)
                history['val_loss'].append(val_loss)
                
                if save_best and save_path and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_model(save_path)
                    if verbose:
                        print(f"  -> Saved best model (val_loss: {val_loss:.4f})")
            
            if verbose:
                msg = f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f}"
                if val_loader is not None:
                    msg += f" | Val Loss: {history['val_loss'][-1]:.4f}"
                print(msg)
        
        if save_path and (val_loader is None or not save_best):
            self.save_model(save_path)
        
        return history
    
    def evaluate(self, data_loader, device: Optional[str] = None) -> float:
        """
        Evaluate the model on a dataset.
        
        Args:
            data_loader: DataLoader for evaluation data
            device (Optional[str]): Device to evaluate on
        
        Returns:
            float: Average loss
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.to(device)
        self.eval()
        
        total_loss = 0.0
        
        with torch.no_grad():
            for data, _ in data_loader:
                data = data.to(device)
                
                if self.use_variational:
                    recon, mu, log_var = self.forward(data)
                    recon_loss = F.mse_loss(recon, data, reduction='mean')
                    kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
                    loss = recon_loss + self.kl_weight * kl_loss
                else:
                    recon = self.forward(data)
                    loss = F.mse_loss(recon, data, reduction='mean')
                
                total_loss += loss.item()
        
        return total_loss / len(data_loader)
    
    def save_model(self, path: str) -> None:
        """
        Save model weights to disk.
        
        Args:
            path (str): Path to save the model
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': {
                'in_channels': self.in_channels,
                'height': self.height,
                'width': self.width,
                'latent_dim': self.latent_dim,
                'hidden_dims': self.hidden_dims,
                'use_variational': self.use_variational
            }
        }, path)
    
    def load_model(self, path: str, device: Optional[str] = None) -> None:
        """
        Load model weights from disk.
        
        Args:
            path (str): Path to the saved model
            device (Optional[str]): Device to load the model to
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        checkpoint = torch.load(path, map_location=device)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.to(device)
    
    def count_parameters(self) -> int:
        """
        Count total trainable parameters.
        
        Returns:
            int: Number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_info(self) -> Dict:
        """
        Get model information for comparison.
        
        Returns:
            Dict: Model statistics including parameter count
        """
        return {
            'name': 'EfficientTSAE',
            'total_parameters': self.count_parameters(),
            'latent_dim': self.latent_dim,
            'hidden_dims': self.hidden_dims,
            'input_shape': (self.in_channels, self.height, self.width),
            'use_variational': self.use_variational
        }
