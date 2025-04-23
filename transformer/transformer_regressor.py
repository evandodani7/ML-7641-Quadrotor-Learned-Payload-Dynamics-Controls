import torch
import torch.nn as nn
import torch.optim as optim
import math

def add_time_feature(x):
    seq_len = x.shape[1]
    time_steps = torch.arange(0, seq_len, device=x.device).float().unsqueeze(0).unsqueeze(-1)
    return torch.cat([x, time_steps.expand(x.shape[0], -1, -1)], dim=-1)  # Append time feature to last dimension

class SinePositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_len, d_model)  # Learnable position embeddings

    def forward(self, x):
        batch_size, seq_len, _ = x.shape  
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)  
        return x + self.pos_embedding(positions)  

class InputEncoder(nn.Module):
    """Encodes state-action pairs into embeddings."""
    def __init__(self, input_dim, embedding_dim):
        super(InputEncoder, self).__init__()
        self.fc = nn.Linear(input_dim, embedding_dim)
        self.batchnorm = nn.BatchNorm2d(1)
        
    def forward(self, x):
        x = self.fc(x)  # (B, 10, embedding_dim)
        x = x.unsqueeze(1)  # Reshape to (B, 1, 100, embedding_dim) for BatchNorm2d
        x = self.batchnorm(x)  # Normalize across the sequence
        x = x.squeeze(1)  # Back to (B, 100, embedding_dim)
        return x
    
class TransformerModel(nn.Module):
    """Transformer model to learn mappings from quadrotor state-action sequence to final payload states."""
    def __init__(self, embedding_dim, num_heads, num_layers, ff_dim):
        super(TransformerModel, self).__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, 
            nhead=num_heads, 
            dim_feedforward=ff_dim, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)
        
    def forward(self, x):
        seq_len = x.size(1)
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(x.device)
        return self.transformer_encoder(x, mask=mask)

class OutputDecoder(nn.Module):
    """Decodes the Transformer output embeddings back to payload states."""
    def __init__(self, embedding_dim, output_dim):
        super(OutputDecoder, self).__init__()
        self.fc = nn.Linear(embedding_dim, output_dim)
        
    def forward(self, x):
        return self.fc(x)
    

class TransformerRegressor(nn.Module):
    """Complete model pipeline."""
    def __init__(self, state_action_dim, payload_dim, embedding_dim, num_heads, num_layers, ff_dim):
        super(TransformerRegressor, self).__init__()
        self.input_encoder = InputEncoder(state_action_dim, embedding_dim)
        self.pos_encoder = SinePositionalEncoding(embedding_dim)
        self.transformer = TransformerModel(embedding_dim, num_heads, num_layers, ff_dim)
        self.output_decoder = OutputDecoder(embedding_dim, payload_dim)
        
    def forward(self, state_action_seq):
        embeddings = self.input_encoder(state_action_seq)  # Encode input
        pos_embeddings = self.pos_encoder(embeddings) # add positional encoding
        #pos_embeddings = add_time_feature(embeddings)
        transformer_out = self.transformer(pos_embeddings)
        predicted_payload_state = self.output_decoder(transformer_out)  # Decode to payload state
        return predicted_payload_state