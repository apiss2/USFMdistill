"""Semantic-FPN style head: top-down FPN, all levels upsampled to stride 4 and summed."""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from .common import conv_bn_relu


class FPNHead(nn.Module):
    def __init__(self, in_channels, num_classes, channels=128, dropout=0.1):
        super().__init__()
        self.lateral = nn.ModuleList([conv_bn_relu(c, channels, 1) for c in in_channels])
        self.smooth = nn.ModuleList([conv_bn_relu(channels, channels, 3) for _ in in_channels])
        self.drop = nn.Dropout2d(dropout)
        self.cls = nn.Conv2d(channels, num_classes, 1)

    def forward(self, stages, out_size):
        lat = [l(s) for l, s in zip(self.lateral, stages)]
        for i in range(len(lat) - 1, 0, -1):
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], size=lat[i - 1].shape[2:], mode="bilinear", align_corners=False)
        size = lat[0].shape[2:]
        y = sum(F.interpolate(m(x), size=size, mode="bilinear", align_corners=False) if x.shape[2:] != size else m(x)
                for m, x in zip(self.smooth, lat))
        return F.interpolate(self.cls(self.drop(y)), size=out_size, mode="bilinear", align_corners=False)


