"""ViT baselines (USFM ViT-B/16, TinyUSFM ViT-Tiny/16) behind the FeatureBackbone interface.

forward(x) -> {"stages": [4 maps @ strides 4/8/16/32], "pooled": [B, C]} for 224x224 input
(relative position bias / absolute pos-embed fix the input size). Maps are built from the raw
outputs of blocks `blocks` (default [3, 5, 7, 11]) with the BEiT-UPerNet recipe: deconv x2 x2
(stride 4), deconv x2 (8), identity (16), maxpool (32). `pooled` is the mean of the final-normed
patch tokens. Everything is trainable.
"""
from __future__ import annotations

import logging
from functools import partial
from pathlib import Path

import timm.models.vision_transformer as tvit
import torch
import torch.nn as nn

from .usfm import ARCH_KWARGS, VisionTransformer, _extract_state_dict

logger = logging.getLogger(__name__)
LN = partial(nn.LayerNorm, eps=1e-6)


def _build_tinyusfm_vit(drop_path: float = 0.0) -> nn.Module:
    """TinyUSFM (ViT-Tiny/16, 192-dim, abs pos-embed, cls token, final `norm`) in timm 1.0 form.

    State-dict keys equal the TinyUSFM checkpoint's keys after stripping the `model.` prefix.
    """
    return tvit.VisionTransformer(
        img_size=224, patch_size=16, embed_dim=192, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=LN, num_classes=0, global_pool="token", class_token=True, drop_path_rate=drop_path)


class ViTFeatureBackbone(nn.Module):
    def __init__(self, kind: str = "usfm", ckpt: str | Path | None = None, blocks=(3, 5, 7, 11),
                 drop_path: float = 0.1):
        super().__init__()
        if kind == "usfm":
            self.vit = VisionTransformer(norm_layer=LN, drop_path_rate=drop_path, **ARCH_KWARGS["pretrain"])
        elif kind == "tinyusfm":
            self.vit = _build_tinyusfm_vit(drop_path)
        else:
            raise ValueError(f"unknown ViT kind {kind!r}")
        self.kind, self.blocks = kind, tuple(blocks)
        self.load_info = None
        if ckpt is not None:
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            self.load_info = self.vit.load_state_dict(_extract_state_dict(sd), strict=False)
            logger.warning("%s load: missing=%s unexpected=%s", kind, self.load_info.missing_keys,
                           self.load_info.unexpected_keys)
        C = self.vit.embed_dim
        self.channels = [C] * 4
        self.strides = [4, 8, 16, 32]
        self.num_features = C
        self.fpn1 = nn.Sequential(nn.ConvTranspose2d(C, C, 2, 2), nn.BatchNorm2d(C), nn.GELU(),
                                  nn.ConvTranspose2d(C, C, 2, 2))
        self.fpn2 = nn.ConvTranspose2d(C, C, 2, 2)
        self.fpn3 = nn.Identity()
        self.fpn4 = nn.MaxPool2d(2)

    @property
    def num_blocks(self) -> int:
        return len(self.vit.blocks)

    def forward(self, x: torch.Tensor) -> dict:
        v = self.vit
        B = x.shape[0]
        if self.kind == "usfm":
            t = v.patch_embed(x)
            t = torch.cat((v.cls_token.expand(B, -1, -1), t), dim=1)
            t = v.pos_drop(t)
            rel = v.rel_pos_bias() if v.rel_pos_bias is not None else None
            run = partial(_call_rel, rel=rel)
        else:
            t = v.patch_embed(x)
            t = v._pos_embed(t)
            t = v.patch_drop(t)
            t = v.norm_pre(t)
            run = _call
        g = int(round((t.shape[1] - 1) ** 0.5))
        feats = []
        for i, blk in enumerate(v.blocks):
            t = run(blk, t)
            if i in self.blocks:
                feats.append(t[:, 1:].transpose(1, 2).reshape(B, -1, g, g))
        stages = [self.fpn1(feats[0]), self.fpn2(feats[1]), self.fpn3(feats[2]), self.fpn4(feats[3])]
        pooled = v.norm(t)[:, 1:].mean(1)
        return {"stages": stages, "pooled": pooled}


def _call(blk, t):
    return blk(t)


def _call_rel(blk, t, rel):
    return blk(t, rel_pos_bias=rel)
