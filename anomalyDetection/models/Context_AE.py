"""
Context Autoencoder for Anomaly Detection

This module implements a basic LSTM-based Autoencoder with Multi-Head Attention
for time series anomaly detection. The model learns to reconstruct normal patterns
during training, and anomalies are detected via high reconstruction error at inference.

Architecture Overview:
- Encoder: Bidirectional LSTM captures temporal context from both past and future
- Attention: Multi-head self-attention weights the importance of different time steps
- Decoder: Bidirectional LSTM reconstructs the input sequence
- Output: Linear projection maps back to original feature space

Key Design Decisions:
- Bidirectional encoding: Allows each time step to have context from entire sequence
- Multi-head attention: Enables learning multiple types of temporal relationships
- Bidirectional decoding: Provides maximum information for reconstruction
  (Note: This can make reconstruction "too easy" - see expert_Context_AE.py for alternatives)

Usage:
    model = LSTMAutoEncoder(seq_len=64, n_features=10, dropout_rate=0.2)
    reconstruction = model(input_sequence)
    reconstruction_error = (reconstruction - input_sequence).pow(2).mean(dim=-1)
"""

import torch
import torch.nn as nn


class LSTMAutoEncoder(nn.Module):
    """
    LSTM-based Autoencoder with Multi-Head Attention for time series anomaly detection.
    
    The model uses an encoder-decoder architecture:
    - Encoder: Bidirectional LSTM extracts temporal features from input sequences
    - Attention: Multi-head self-attention allows the model to focus on relevant time steps
    - Decoder: Bidirectional LSTM reconstructs the original input from encoded features
    
    For anomaly detection:
    - Train on normal data only
    - At inference, compute reconstruction error (MSE between input and output)
    - High reconstruction error indicates potential anomalies
    
    Attributes:
        seq_len (int): Expected sequence length of inputs
        n_features (int): Number of features per time step
        encoder (nn.LSTM): Bidirectional LSTM encoder
        attention (nn.MultiheadAttention): Multi-head self-attention layer
        decoder_lstm (nn.LSTM): Bidirectional LSTM decoder
        output_layer (nn.Linear): Projects decoder output to original feature dimension
    """
    
    def __init__(self, seq_len, n_features, dropout_rate=0.0):
        """
        Initialize the LSTM AutoEncoder.
        
        Args:
            seq_len (int): Length of input sequences (number of time steps).
                          Used for architecture configuration.
            n_features (int): Number of input features per time step.
                            Determines input and output dimensions.
            dropout_rate (float): Dropout probability for regularization (default: 0.0).
                                Higher values (e.g., 0.2-0.5) help prevent overfitting
                                and enable MC Dropout for uncertainty estimation.
        """
        super(LSTMAutoEncoder, self).__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        hidden_size = 64  # LSTM hidden dimension; balances capacity vs. efficiency
        
        # =============================================================================
        # ENCODER: Bidirectional LSTM
        # =============================================================================
        # Bidirectional LSTM processes the sequence in both forward and backward directions.
        # Benefits:
        # - Each time step has access to context from the entire sequence
        # - Better captures long-range dependencies
        # - Output dimension: hidden_size * 2 (concatenation of forward and backward)
        self.encoder = nn.LSTM(
            n_features, hidden_size, batch_first=True, bidirectional=True
        )
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # =============================================================================
        # ATTENTION: Multi-Head Self-Attention
        # =============================================================================
        # Self-attention allows the model to weigh the importance of different time steps
        # when creating representations for reconstruction.
        # Benefits:
        # - Captures non-local temporal dependencies beyond LSTM's sequential processing
        # - 8 attention heads allow learning diverse temporal relationships
        # - Helps focus on the most informative parts of the sequence
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2, num_heads=8, batch_first=True
        )
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # =============================================================================
        # DECODER: Bidirectional LSTM
        # =============================================================================
        # Bidirectional decoder reconstructs the sequence from attended features.
        # Note: Bidirectional decoding uses future information, which can make
        # reconstruction too easy and reduce anomaly sensitivity. For better anomaly
        # detection, consider using causal (unidirectional) decoder (see expert_Context_AE.py).
        self.decoder_lstm = nn.LSTM(
            hidden_size * 2, hidden_size * 2, batch_first=True, bidirectional=True
        )
        self.dropout3 = nn.Dropout(dropout_rate)
        
        # =============================================================================
        # OUTPUT LAYER: Linear Projection
        # =============================================================================
        # Project decoder output back to original feature dimension.
        # Input size is hidden_size * 4 because decoder is bidirectional
        # (hidden_size * 2 from forward + hidden_size * 2 from backward).
        self.output_layer = nn.Linear(hidden_size * 4, n_features)

    def forward(self, x):
        """
        Forward pass through the LSTM AutoEncoder.
        
        Args:
            x (Tensor): Input tensor of shape [batch_size, seq_len, n_features].
                       Each sample is a sequence of feature vectors over time.
        
        Returns:
            Tensor: Reconstructed output of shape [batch_size, seq_len, n_features].
                   Should closely match input for normal patterns; high deviation
                   indicates potential anomalies.
        """
        # Encoder: Extract temporal features using bidirectional LSTM
        # Output shape: [batch_size, seq_len, hidden_size * 2]
        encoder_outputs, _ = self.encoder(x)
        encoder_outputs = self.dropout1(encoder_outputs)
        
        # Attention: Weight time steps based on their relevance
        # Self-attention with query=key=value all from encoder outputs
        # Output shape: [batch_size, seq_len, hidden_size * 2]
        attn_output, _ = self.attention(encoder_outputs, encoder_outputs, encoder_outputs)
        attn_output = self.dropout2(attn_output)
        
        # Decoder: Reconstruct sequence from attended features
        # Output shape: [batch_size, seq_len, hidden_size * 4] (bidirectional)
        x_decoded, _ = self.decoder_lstm(attn_output)
        x_decoded = self.dropout3(x_decoded)
        
        # Output: Project back to original feature dimension
        # Output shape: [batch_size, seq_len, n_features]
        return self.output_layer(x_decoded)

    def mc_dropout_forward(self, x, num_samples=100):
        """
        Monte Carlo Dropout: Run model multiple times with dropout enabled
        to estimate prediction uncertainty.
        
        MC Dropout is a Bayesian approximation technique that provides uncertainty
        estimates without modifying the model architecture. By running inference
        with dropout enabled multiple times:
        - The variance across predictions estimates epistemic uncertainty
        - High variance indicates model is uncertain about the prediction
        - This uncertainty can be combined with reconstruction error for better
          anomaly detection (anomalies often have both high error AND high uncertainty)
        
        Args:
            x (Tensor): Input tensor of shape [batch_size, seq_len, n_features].
            num_samples (int): Number of stochastic forward passes (default: 100).
                             More samples provide better uncertainty estimates but
                             increase computational cost linearly.
        
        Returns:
            Tensor: Stacked predictions of shape [num_samples, batch_size, seq_len, n_features].
                   Use predictions.mean(dim=0) for expected reconstruction.
                   Use predictions.std(dim=0) for uncertainty estimate.
        """
        self.train()  # Keep dropout enabled during inference
        predictions = []
        with torch.no_grad():
            for _ in range(num_samples):
                pred = self.forward(x)
                predictions.append(pred)
        self.eval()
        return torch.stack(predictions)
