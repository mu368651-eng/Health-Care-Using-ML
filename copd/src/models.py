import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional

class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float = 0.3, output_dim: int = 1):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x_num, x_cat=None):
        return self.network(x_num).squeeze(-1)

class FTTransformer(nn.Module):
    def __init__(self, num_features: int, cat_dims: Dict[str, int], d_token: int = 64, 
                 n_heads: int = 4, n_layers: int = 3, dropout: float = 0.2, output_dim: int = 1):
        super().__init__()
        self.num_features = num_features
        self.cat_dims = cat_dims
        self.d_token = d_token
        
        self.num_proj = nn.Linear(num_features, d_token) if num_features > 0 else None
        
        self.cat_embeddings = nn.ModuleDict()
        for name, dim in cat_dims.items():
            self.cat_embeddings[name] = nn.Embedding(dim, d_token)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=d_token * 4,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token))
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.Linear(d_token, d_token),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token, output_dim)
        )
    
    def forward(self, x_num, x_cat):
        tokens = []
        
        if self.num_proj is not None:
            num_tokens = self.num_proj(x_num).unsqueeze(1)
            tokens.append(num_tokens)
        
        for i, name in enumerate(self.cat_dims.keys()):
            cat_tokens = self.cat_embeddings[name](x_cat[:, i]).unsqueeze(1)
            tokens.append(cat_tokens)
        
        if not tokens:
            return torch.zeros(x_num.size(0), 1, device=x_num.device).squeeze(-1)
        
        x = torch.cat(tokens, dim=1)
        cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        x = self.transformer(x)
        cls_output = x[:, 0]
        
        return self.head(cls_output).squeeze(-1)

class TabNet(nn.Module):
    def __init__(self, input_dim: int, n_d: int = 64, n_a: int = 64, n_steps: int = 5, 
                 gamma: float = 1.3, output_dim: int = 1):
        super().__init__()
        self.input_dim = input_dim
        self.n_d = n_d
        self.n_a = n_a
        self.n_steps = n_steps
        self.gamma = gamma
        
        self.initial_bn = nn.BatchNorm1d(input_dim)
        
        self.encoder = nn.ModuleList()
        for step in range(n_steps):
            step_encoder = nn.Sequential(
                nn.Linear(input_dim if step == 0 else n_d + n_a, n_d + n_a),
                nn.BatchNorm1d(n_d + n_a),
                nn.GLU(dim=1)
            )
            self.encoder.append(step_encoder)
        
        self.attentive_transformer = nn.ModuleList()
        for step in range(n_steps):
            transformer = nn.Sequential(
                nn.Linear(n_a, input_dim),
                nn.BatchNorm1d(input_dim),
                nn.Softmax(dim=1)
            )
            self.attentive_transformer.append(transformer)
        
        self.final = nn.Linear(n_a, output_dim)
    
    def forward(self, x_num, x_cat=None):
        x = self.initial_bn(x_num)
        prior = torch.ones_like(x)
        M_loss = 0
        output = None
        
        for step in range(self.n_steps):
            x_encoder = self.encoder[step](x * prior)
            d = x_encoder[:, :self.n_d]
            a = x_encoder[:, self.n_d:]
            
            if output is None:
                output = d
            else:
                output = output + d
            
            if step < self.n_steps - 1:
                mask = self.attentive_transformer[step](a)
                prior = prior * (self.gamma - mask)
                M_loss += mask.mean()
        
        return self.final(output).squeeze(-1)