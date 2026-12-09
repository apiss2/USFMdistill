"""Unified CNN student backbone interface built on timm ``features_only`` models."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn

TARGET_STRIDES = (4, 8, 16, 32)


def _select_indices(reductions: list[int], strides=TARGET_STRIDES) -> list[int]:
    idx = []
    for s in strides:
        if s not in reductions:
            raise ValueError(f"No feature level with stride {s}; available strides: {reductions}")
        idx.append(reductions.index(s))
    return idx


class FeatureBackbone(nn.Module):
    """forward(x) -> {"stages": [4 maps at strides 4/8/16/32], "pooled": GAP of last stage}."""

    def __init__(self, timm_name: str, pretrained: bool = False, **kwargs):
        super().__init__()
        # Probe the feature levels (cheap, never downloads weights).
        probe = timm.create_model(timm_name, pretrained=False, features_only=True)
        reductions = list(probe.feature_info.reduction())
        all_indices = list(probe.feature_info.out_indices)
        del probe
        pick = _select_indices(reductions)
        out_indices = tuple(all_indices[i] for i in pick)
        self.model = timm.create_model(
            timm_name, pretrained=pretrained, features_only=True, out_indices=out_indices, **kwargs
        )
        self.timm_name = timm_name
        self.channels: list[int] = list(self.model.feature_info.channels())
        self.strides: list[int] = list(self.model.feature_info.reduction())
        assert self.strides == list(TARGET_STRIDES), self.strides
        self.num_features = self.channels[-1]

    def forward(self, x: torch.Tensor) -> dict:
        stages = list(self.model(x))
        return {"stages": stages, "pooled": stages[-1].mean(dim=(2, 3))}
