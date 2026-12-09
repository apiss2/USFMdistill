from __future__ import annotations

import torch
import torch.nn as nn


class ClsHead(nn.Module):
    """LayerNorm -> (Linear | Linear-GELU-Dropout-Linear) on the backbone's `pooled` feature."""

    def __init__(self, in_dim: int, num_classes: int, hidden: int = 0, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        if hidden > 0:
            self.fc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, num_classes))
        else:
            self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, feats: dict) -> torch.Tensor:
        return self.fc(self.drop(self.norm(feats["pooled"])))
