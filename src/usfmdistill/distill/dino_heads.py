"""Student-side DINO/iBOT projection heads whose output lives in the teacher feature space."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .prototypes import FixedPrototypes


class DINOHead(nn.Module):
    """Image-level head: MLP(in_dim -> hidden -> hidden -> bottleneck) then L2-normalize.

    forward(x [B, in_dim], prototypes=None, temp=1.0) -> (emb [B, bottleneck] unit-norm,
    logits [B, K] = cos(emb, C)/temp or None).  Bottleneck should equal the teacher dim (768).
    """

    def __init__(self, in_dim: int, hidden_dim: int = 2048, bottleneck_dim: int = 768, n_layers: int = 3):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (n_layers - 1) + [bottleneck_dim]
        layers = []
        for i in range(n_layers):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < n_layers - 1:
                layers.append(nn.GELU())
        self.mlp = nn.Sequential(*layers)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, prototypes: FixedPrototypes | None = None, temp: float = 1.0):
        emb = F.normalize(self.mlp(x).float(), dim=-1)
        logits = prototypes.logits(emb, temp) if prototypes is not None else None
        return emb, logits


class PatchDINOHead(nn.Module):
    """Patch-level head with 1x1 convs for [B, in_dim, H, W] maps (e.g. stride-16 resized to 14x14).

    forward(x, prototypes=None, temp=1.0) -> (emb [B, bottleneck, H, W] unit-norm over channels,
    logits [B, K, H, W] or None).
    """

    def __init__(self, in_dim: int, hidden_dim: int = 2048, bottleneck_dim: int = 768, n_layers: int = 3):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (n_layers - 1) + [bottleneck_dim]
        layers = []
        for i in range(n_layers):
            layers.append(nn.Conv2d(dims[i], dims[i + 1], 1))
            if i < n_layers - 1:
                layers.append(nn.GELU())
        self.mlp = nn.Sequential(*layers)
        self.apply(DINOHead._init)

    def forward(self, x: torch.Tensor, prototypes: FixedPrototypes | None = None, temp: float = 1.0):
        emb = F.normalize(self.mlp(x).float(), dim=1)
        logits = prototypes.logits(emb, temp) if prototypes is not None else None
        return emb, logits
