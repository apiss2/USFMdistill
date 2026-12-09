"""UPerNet decoder (PPM on the stride-32 map + FPN, fused at stride 4); self-contained, no mmseg."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import conv_bn_relu


class PPM(nn.Module):
    def __init__(self, cin, cout, scales=(1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(s), conv_bn_relu(cin, cout, 1)) for s in scales])
        self.bottleneck = conv_bn_relu(cin + len(scales) * cout, cout, 3)

    def forward(self, x):
        outs = [x] + [F.interpolate(s(x), size=x.shape[2:], mode="bilinear", align_corners=False) for s in self.stages]
        return self.bottleneck(torch.cat(outs, 1))


class UPerNetHead(nn.Module):
    def __init__(self, in_channels, num_classes, channels=128, pool_scales=(1, 2, 3, 6), dropout=0.1):
        super().__init__()
        self.ppm = PPM(in_channels[-1], channels, pool_scales)
        self.lateral = nn.ModuleList([conv_bn_relu(c, channels, 1) for c in in_channels[:-1]])
        self.fpn = nn.ModuleList([conv_bn_relu(channels, channels, 3) for _ in in_channels[:-1]])
        self.fuse = conv_bn_relu(channels * len(in_channels), channels, 3)
        self.drop = nn.Dropout2d(dropout)
        self.cls = nn.Conv2d(channels, num_classes, 1)

    def forward(self, stages, out_size):
        lat = [l(s) for l, s in zip(self.lateral, stages[:-1])] + [self.ppm(stages[-1])]
        for i in range(len(lat) - 1, 0, -1):
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], size=lat[i - 1].shape[2:], mode="bilinear", align_corners=False)
        outs = [self.fpn[i](lat[i]) for i in range(len(lat) - 1)] + [lat[-1]]
        outs = [outs[0]] + [F.interpolate(o, size=outs[0].shape[2:], mode="bilinear", align_corners=False) for o in outs[1:]]
        y = self.cls(self.drop(self.fuse(torch.cat(outs, 1))))
        return F.interpolate(y, size=out_size, mode="bilinear", align_corners=False)
