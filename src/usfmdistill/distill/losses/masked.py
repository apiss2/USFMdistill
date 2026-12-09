"""Spatial branch of Domain-Separated MIM (TinyUSFM-derived, CNN-compatible interpretation).

The student sees an image whose masked 16x16 patches were replaced by a learnable mask token and
must predict the teacher's features of the UNMASKED image; the loss is evaluated only at masked
patches (iBOT / BEiT feature-regression style), instead of TinyUSFM's pixel decoder.
"""
import torch
import torch.nn.functional as F

from .dense_feat import layer_norm_map


def masked_feature_loss(pred, target, mask, kind="smooth_l1", normalize_target=True):
    """pred, target [B, C, H, W] (target = teacher features of the unmasked image); mask [B, H, W] bool.

    Returns per-image loss [B] = mean over that image's masked patches (0 for unmasked images) and the
    boolean [B] of images that have at least one masked patch.
    """
    if normalize_target:
        target = layer_norm_map(target)
    err = F.smooth_l1_loss(pred, target, reduction="none") if kind == "smooth_l1" else F.mse_loss(pred, target, reduction="none")
    err = err.mean(1)  # [B, H, W], mean over channels
    m = mask.to(err.dtype)
    cnt = m.sum((1, 2))
    per_img = (err * m).sum((1, 2)) / cnt.clamp_min(1.0)
    return per_img, cnt > 0
