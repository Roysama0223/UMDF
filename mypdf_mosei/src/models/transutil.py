import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

class TransformerShapeConverter(nn.Module):
    def __init__(self, input_dim, output_dim, num_layers=2, num_heads=4):
        super(TransformerShapeConverter, self).__init__()
        if input_dim == 35:
            num_heads = 5
        elif input_dim == 74:
            num_heads = 2
        self.transformer = TransformerEncoder(
            TransformerEncoderLayer(d_model=input_dim, nhead=num_heads),
            num_layers=num_layers
        )
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        # x shape: (batch_size, 50, input_dim)
        x = x.permute(1, 0, 2)  # shape: (50, batch_size, input_dim)
        x = self.transformer(x)  # shape: (50, batch_size, input_dim)
        x = x.mean(dim=0)  # shape: (batch_size, input_dim)
        x = self.fc(x)     # shape: (batch_size, output_dim)
        return x
    

class ShapeConverter(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(ShapeConverter, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        # x shape: (batch_size, 50, input_dim)
        # Aggregate over the time steps (50) using mean
        x = x.mean(dim=1)  # shape: (batch_size, input_dim)
        x = self.fc(x)     # shape: (batch_size, output_dim)
        return x