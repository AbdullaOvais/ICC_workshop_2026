"""
Expert Context Autoencoder for Anomaly Detection

This enhanced LSTM-based Autoencoder incorporates several architectural improvements
for better anomaly detection performance:

1. RESIDUAL SKIP CONNECTIONS (High ROI):
   - Problem: Pure encoder-decoder pipelines over-smooth reconstructions and lose
     fine-grained temporal details, which hurts anomaly sensitivity.
   - Solution: Add skip connections from encoder to decoder, allowing the decoder
     to access original temporal patterns directly, improving reconstruction fidelity
     for normal patterns while making anomalies more detectable.

2. HIERARCHICAL TEMPORAL ENCODING (Low Cost, High Impact):
   - Problem: Single-resolution LSTM struggles to capture both fast and slow dynamics.
   - Solution: Encode at two temporal scales (fine and coarse), then combine them.
     This allows the model to capture patterns at different time granularities.

3. CAUSAL DECODER (Very Cheap):
   - Problem: Bidirectional decoder uses future information, making reconstruction
     too easy and masking anomalies in the process.
   - Solution: Replace bidirectional decoder LSTM with unidirectional (causal) LSTM
     that only looks at past information, making the reconstruction task appropriately
     difficult and improving anomaly sensitivity.

4. FEATURE-WISE GATING (Minimal but Powerful):
   - Problem: All input features are treated equally, even noisy or irrelevant ones.
   - Solution: Add learnable feature gates that allow the model to adaptively weight
     different input features, suppressing noise and emphasizing important signals.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExpertLSTMAutoEncoder(nn.Module):
    """
    Enhanced LSTM-based Autoencoder with:
    - Feature-wise gating for adaptive feature weighting
    - Hierarchical temporal encoding for multi-scale pattern capture
    - Multi-head attention for focusing on important time steps
    - Causal decoder to prevent using future information
    - Residual skip connections for preserving fine-grained details
    
    This architecture is specifically designed for anomaly detection where:
    - Normal patterns should be reconstructed accurately
    - Anomalies should produce high reconstruction error
    """
    
    def __init__(self, seq_len, n_features, dropout_rate=0.0, temporal_downsample_factor=2):
        """
        Initialize the Expert LSTM AutoEncoder.
        
        Args:
            seq_len (int): Length of input sequences (number of time steps)
            n_features (int): Number of input features per time step
            dropout_rate (float): Dropout probability for regularization (default: 0.0)
            temporal_downsample_factor (int): Factor for temporal downsampling in 
                hierarchical encoding (default: 2). Higher values capture longer-range
                patterns in the coarse encoder.
        """
        super(ExpertLSTMAutoEncoder, self).__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.temporal_downsample_factor = temporal_downsample_factor
        hidden_size = 64
        
        # =============================================================================
        # FEATURE-WISE GATING (Feature 4)
        # =============================================================================
        # Learnable gates for each input feature. Initialized to ones (all features 
        # equally weighted initially). During training, the model learns to:
        # - Suppress noisy or irrelevant features (gates → 0)
        # - Emphasize important features (gates → higher values)
        # This is particularly useful when input features have varying signal-to-noise ratios.
        self.feature_gate = nn.Parameter(torch.ones(n_features))
        
        # =============================================================================
        # ENCODER: Bidirectional LSTM (Fine Scale)
        # =============================================================================
        # Bidirectional encoding captures both past and future context for each time step.
        # Output dimension is hidden_size * 2 due to bidirectionality.
        self.encoder = nn.LSTM(
            n_features, hidden_size, batch_first=True, bidirectional=True
        )
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # =============================================================================
        # ENCODER: Coarse Scale for Hierarchical Temporal Encoding (Feature 2)
        # =============================================================================
        # A separate encoder operating on downsampled input (every 2nd time step).
        # This captures slower dynamics and longer-range dependencies.
        # Combined with fine-scale encoding, it provides multi-resolution temporal understanding.
        self.encoder_coarse = nn.LSTM(
            n_features, hidden_size, batch_first=True, bidirectional=True
        )
        
        # =============================================================================
        # MULTI-HEAD ATTENTION
        # =============================================================================
        # Attention mechanism allows the model to focus on the most relevant time steps
        # for reconstruction. With 8 heads, it can learn different types of temporal
        # relationships simultaneously.
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2, num_heads=8, batch_first=True
        )
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # =============================================================================
        # DECODER: Causal (Unidirectional) LSTM (Feature 3)
        # =============================================================================
        # Unlike the original bidirectional decoder, this uses unidirectional LSTM.
        # REASON: Bidirectional decoders "cheat" by using future information to 
        # reconstruct the current time step, making reconstruction artificially easy.
        # This masks anomalies because even unusual patterns can be reconstructed
        # when future context is available.
        # Causal decoder only sees past and present, making the task appropriately
        # difficult and improving anomaly detection sensitivity.
        self.decoder_lstm = nn.LSTM(
            hidden_size * 2, hidden_size * 2, batch_first=True, bidirectional=False
        )
        self.dropout3 = nn.Dropout(dropout_rate)
        
        # =============================================================================
        # OUTPUT LAYER
        # =============================================================================
        # Project decoder output back to original feature dimension.
        # Note: Output size is hidden_size * 2 (not *4) because decoder is unidirectional.
        self.output_layer = nn.Linear(hidden_size * 2, n_features)

    def forward(self, x):
        """
        Forward pass through the Expert LSTM AutoEncoder.
        
        Args:
            x (Tensor): Input tensor of shape [batch_size, seq_len, n_features]
        
        Returns:
            Tensor: Reconstructed output of shape [batch_size, seq_len, n_features]
        """
        # =========================================================================
        # STEP 1: Feature-Wise Gating
        # =========================================================================
        # Apply learnable gates to input features. This allows the model to
        # learn which features are important for reconstruction.
        # Shape: [batch, seq_len, n_features] * [n_features] → [batch, seq_len, n_features]
        x = x * self.feature_gate
        
        # =========================================================================
        # STEP 2: Hierarchical Temporal Encoding
        # =========================================================================
        # Fine scale: Full resolution encoding
        # Captures fast dynamics and local temporal patterns
        h_fine, _ = self.encoder(x)
        h_fine = self.dropout1(h_fine)
        
        # Coarse scale: Downsampled encoding (every nth time step)
        # Captures slow dynamics and global temporal patterns
        x_coarse = x[:, ::self.temporal_downsample_factor, :]
        h_coarse, _ = self.encoder_coarse(x_coarse)
        
        # Upsample coarse features to match fine scale dimensions
        # Using interpolation to restore original temporal resolution
        # transpose(1,2): [B, T/factor, H] → [B, H, T/factor] for interpolation
        h_coarse = F.interpolate(
            h_coarse.transpose(1, 2),
            size=h_fine.size(1),
            mode="nearest"
        ).transpose(1, 2)  # Back to [B, T, H]
        
        # Combine fine and coarse scale features
        # This multi-scale representation captures both fast and slow temporal patterns
        # Apply dropout to the combination for uncertainty estimation
        combined_features = h_fine + h_coarse
        if self.training:
            combined_features = F.dropout(combined_features, p=0.1, training=self.training)
        encoder_outputs = combined_features
        
        # =========================================================================
        # STEP 3: Multi-Head Attention
        # =========================================================================
        # Self-attention allows the model to weigh the importance of different
        # time steps when creating the representation for reconstruction.
        attn_output, _ = self.attention(encoder_outputs, encoder_outputs, encoder_outputs)
        attn_output = self.dropout2(attn_output)
        
        # =========================================================================
        # STEP 4: Causal Decoding with Residual Skip Connection
        # =========================================================================
        # Decode using unidirectional LSTM (no future information leakage)
        x_decoded, _ = self.decoder_lstm(attn_output)
        x_decoded = self.dropout3(x_decoded)
        
        # RESIDUAL SKIP CONNECTION (Feature 1)
        # Add encoder outputs directly to decoder outputs.
        # This preserves fine-grained temporal details that might be lost
        # during the encoding-attention-decoding process.
        # Benefits:
        # - Reduces over-smoothing of reconstructions
        # - Maintains temporal fidelity for normal patterns
        # - Anomalies (which weren't seen during training) still produce high error
        x_decoded = x_decoded + encoder_outputs
        
        # =========================================================================
        # STEP 5: Output Projection
        # =========================================================================
        # Project combined features back to original feature space
        return self.output_layer(x_decoded)

    def mc_dropout_forward(self, x, num_samples=100):
        """
        Monte Carlo Dropout: Run model multiple times with dropout enabled
        to estimate prediction uncertainty.
        
        This is crucial for anomaly detection because:
        - High uncertainty often indicates unusual patterns
        - Combining reconstruction error with uncertainty improves detection
        
        Now includes dropout on the encoded value combination (h_fine + h_coarse)
        for better uncertainty estimation in the encoding phase.
        
        Args:
            x (Tensor): Input tensor of shape [batch_size, seq_len, n_features]
            num_samples (int): Number of forward passes for uncertainty estimation
        
        Returns:
            Tensor: Stacked predictions of shape [num_samples, batch_size, seq_len, n_features]
        """
        self.train()  # Keep dropout enabled during inference
        predictions = []
        with torch.no_grad():
            for _ in range(num_samples):
                pred = self.forward(x)
                predictions.append(pred)
        self.eval()
        return torch.stack(predictions)

    def compute_anomaly_score(self, x, num_samples=100, batch_size=32):
        """
        Compute anomaly scores using MC Dropout.
        
        Args:
            x (Tensor): Input tensor of shape [total_samples, seq_len, n_features]
            num_samples (int): Number of MC samples for uncertainty estimation
            batch_size (int): Batch size for processing to avoid OOM
        
        Returns:
            Dict[str, Tensor]: Dictionary containing:
                - 'reconstruction_error': Per-sample MSE [total_samples]
                - 'uncertainty': Per-sample uncertainty [total_samples] 
                - 'anomaly_score': Combined score [total_samples]
        """
        self.eval()
        all_recon_errors = []
        all_uncertainties = []
        
        # Process in batches to avoid OOM
        for i in range(0, x.size(0), batch_size):
            batch_x = x[i:i+batch_size]
            
            # Get MC samples for this batch
            predictions = self.mc_dropout_forward(batch_x, num_samples=num_samples)  # [num_samples, batch_size, seq_len, n_features]
            
            # Mean prediction across samples
            pred_mean = predictions.mean(dim=0)  # [batch_size, seq_len, n_features]
            
            # Reconstruction error (MSE per sample)
            recon_error = F.mse_loss(pred_mean, batch_x, reduction='none').mean(dim=[1, 2])  # [batch_size]
            
            # Uncertainty (variance across samples, averaged over seq_len and features)
            pred_std = predictions.std(dim=0)  # [batch_size, seq_len, n_features]
            uncertainty = pred_std.mean(dim=[1, 2])  # [batch_size]
            
            all_recon_errors.append(recon_error)
            all_uncertainties.append(uncertainty)
        
        # Concatenate all results
        recon_error = torch.cat(all_recon_errors, dim=0)
        uncertainty = torch.cat(all_uncertainties, dim=0)
        
        # Combined anomaly score (you can adjust weighting)
        anomaly_score = recon_error + uncertainty
        
        return {
            'reconstruction_error': recon_error,
            'uncertainty': uncertainty,
            'anomaly_score': anomaly_score
        }
