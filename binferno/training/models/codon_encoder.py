"""L2-normalized RSCU block for concatenation before the shared SimCLR MLP."""
import torch
from torch import nn
from torch.nn import functional as F


class CodonEncoder(nn.Module):
    def __init__(self, input_dim=59, hidden_dim=64, output_dim=128,
                 alpha=0.05, tau=300.0):
        super().__init__()
        if not 0 <= alpha <= 1 or tau <= 0:
            raise ValueError("Invalid residual strength or reliability constant")
        # Accept legacy alpha and tau for CLI compatibility only.
        self.output_dim = output_dim
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                     nn.LayerNorm(hidden_dim), nn.GELU(),
                                     nn.Linear(hidden_dim, output_dim))

    def forward(self, features, counts):
        if features.ndim != 2 or counts.numel() != len(features):
            raise ValueError("Expected aligned RSCU features and codon counts")
        present = counts.reshape(-1, 1).to(features.device) > 0
        encoded = F.normalize(self.encoder(features).float(), dim=-1)
        # Mask after encoding so biases cannot create signal for missing views.
        return encoded.masked_fill(~present, 0.0)
