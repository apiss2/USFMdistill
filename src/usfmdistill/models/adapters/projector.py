import torch.nn as nn


class DenseProjector(nn.Module):
    """1x1 conv -> BN -> GELU -> 1x1 conv, mapping a student map to teacher dim."""

    def __init__(self, in_ch: int, out_ch: int = 768, hidden: int | None = None):
        super().__init__()
        hidden = hidden or out_ch
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 1), nn.BatchNorm2d(hidden), nn.GELU(), nn.Conv2d(hidden, out_ch, 1)
        )

    def forward(self, x):
        return self.net(x)


class GlobalProjector(nn.Module):
    """MLP mapping pooled student feature [B, C] to teacher dim."""

    def __init__(self, in_dim: int, out_dim: int = 768, hidden: int | None = None):
        super().__init__()
        hidden = hidden or out_dim
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(x)


class StagewiseProjectors(nn.Module):
    """One DenseProjector per student stage plus a GlobalProjector."""

    def __init__(self, channels, out_dim: int = 768):
        super().__init__()
        self.dense = nn.ModuleList(DenseProjector(c, out_dim) for c in channels)
        self.glob = GlobalProjector(channels[-1], out_dim)
