import torch
import torch.nn.functional as F


def layer_norm_map(x):
    """Non-affine per-token LayerNorm over channels of a [B, C, H, W] map."""
    return F.layer_norm(x.permute(0, 2, 3, 1), x.shape[1:2]).permute(0, 3, 1, 2)


def dense_feat_loss(pred, target, kind="smooth_l1", cosine_weight=0.0, normalize_target=True, reduction="mean"):
    """pred, target: [B, C, H, W]. Target is layer-normed per token (non-affine) over C.

    reduction="mean" -> scalar; "none" -> per-sample loss [B] (mean over C, H, W), whose batch mean
    equals the scalar loss.
    """
    if normalize_target:
        target = layer_norm_map(target)
    red = "mean" if reduction == "mean" else "none"
    if kind == "smooth_l1":
        loss = F.smooth_l1_loss(pred, target, reduction=red)
    elif kind == "mse":
        loss = F.mse_loss(pred, target, reduction=red)
    else:
        raise ValueError(kind)
    cos = (1 - F.cosine_similarity(pred, target, dim=1)) if cosine_weight > 0 else None
    if reduction == "none":
        loss = loss.flatten(1).mean(1)
        if cos is not None:
            loss = loss + cosine_weight * cos.flatten(1).mean(1)
        return loss
    if cos is not None:
        loss = loss + cosine_weight * cos.mean()
    return loss
