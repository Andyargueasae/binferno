"""Optional bounded residual module for subsequent SimCLR integration."""
import torch
from torch import nn
from torch.nn import functional as F


class CodonEncoder(nn.Module):
    def __init__(self, input_dim=59, hidden_dim=64, output_dim=128,
                 alpha=0.05, tau=300.0):
        super().__init__()
        if not 0 <= alpha <= 1 or tau <= 0:
            raise ValueError("Invalid residual strength or reliability constant")
        self.alpha = alpha
        self.tau = tau
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                     nn.LayerNorm(hidden_dim), nn.GELU(),
                                     nn.Linear(hidden_dim, output_dim))

    def forward(self, canonical, features, counts):
        if canonical.ndim != 2 or features.ndim != 2 or counts.numel() != len(canonical):
            raise ValueError("Expected aligned batch matrices and codon counts")
        counts = counts.reshape(-1, 1).to(device=canonical.device, dtype=torch.float32).clamp_min(0)
        weight = counts / (counts + self.tau)
        residual = F.normalize(self.encoder(features).float(), dim=-1)
        scale = canonical.float().norm(dim=-1, keepdim=True).detach()
        return canonical.float() + self.alpha * weight * scale * residual
