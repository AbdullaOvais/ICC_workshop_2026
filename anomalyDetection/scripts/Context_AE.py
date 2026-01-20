import torch
import torch.nn as nn

class LSTMAutoEncoder(nn.Module):
    """
    LSTM-based Autoencoder with Multi-Head Attention.
    - Bidirectional encoder for capturing temporal context
    - Attention mechanism for focusing on important time steps
    - Decoding to reconstruct input sequences
    """
    def __init__(self, seq_len, n_features, dropout_rate=0.0):
        super(LSTMAutoEncoder, self).__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        hidden_size = 64
        
        # Encoder: Bidirectional LSTM
        self.encoder = nn.LSTM(
            n_features, hidden_size, batch_first=True, bidirectional=True
        )
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # Attention: Multi-head attention for feature weighting
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size*2, num_heads=8, batch_first=True
        )
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # Decoder: Bidirectional LSTM
        self.decoder_lstm = nn.LSTM(
            hidden_size*2, hidden_size*2, batch_first=True, bidirectional=True
        )
        self.dropout3 = nn.Dropout(dropout_rate)
        
        # Output layer: Project back to input dimension
        self.output_layer = nn.Linear(hidden_size*4, n_features)

    def forward(self, x):
        # Encoder
        encoder_outputs, _ = self.encoder(x)
        encoder_outputs = self.dropout1(encoder_outputs)
        
        # Attention
        attn_output, _ = self.attention(encoder_outputs, encoder_outputs, encoder_outputs)
        attn_output = self.dropout2(attn_output)
        
        # Decoder
        x_decoded, _ = self.decoder_lstm(attn_output)
        x_decoded = self.dropout3(x_decoded)
        
        # Output
        return self.output_layer(x_decoded)

    def mc_dropout_forward(self, x, num_samples=100):
        """MC Dropout: Run model multiple times to get uncertainty estimates"""
        self.train()  # Keep dropout enabled
        predictions = []
        with torch.no_grad():
            for _ in range(num_samples):
                pred = self.forward(x)
                predictions.append(pred)
        self.eval()
        return torch.stack(predictions)
