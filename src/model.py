import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x

class PatchTransformer(nn.Module):
    def __init__(self, n_features=16, patch_size=2, d_model=128, n_heads=8, n_layers=4):
        """
        Blueprint Page 3: Transformer Architecture for Glucose Prediction
        """
        super().__init__()
        self.patch_size = patch_size
        self.n_features = n_features
        
        # 1. Linear Projection (Flattening the 2x16 patch into d_model dimension)
        patch_dim = patch_size * n_features
        self.projection = nn.Linear(patch_dim, d_model)
        
        # 2. Positional Encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # 3. Transformer Encoder (4 layers, 8 heads as per PDF)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_heads, 
            dim_feedforward=d_model * 4,
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # 4. Final Prediction Head (Outputting 1 continuous Glucose value)
        self.fc_out = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # Input shape from DataLoader: [batch_size, 3_patches, 2_timesteps, 16_features]
        batch_size, n_patches, p_size, n_feat = x.shape
        
        # Flatten patches: [batch_size, 3_patches, 32]
        x = x.view(batch_size, n_patches, -1)
        
        # Project to 128 dimensions: [batch_size, 3_patches, 128]
        x = self.projection(x)
        
        # Add Positional Encoding
        x = self.pos_encoder(x)
        
        # Pass through Transformer Encoder
        x = self.transformer(x)
        
        # Mean Pooling (Average the 3 patches)
        x = x.mean(dim=1) 
        
        # Final prediction: [batch_size, 1]
        out = self.fc_out(x)
        return out

if __name__ == "__main__":
    print("✅ model.py is successfully loaded with PatchTransformer!")