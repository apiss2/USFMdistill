import torch
import torch.nn.functional as F


def dense_feat_loss(pred, target, kind="smooth_l1", cosine_weight=0.0, normalize_target=True):
    """pred, target: [B, C, H, W]. Target is layer-normed per token (non-affine) over C."""
    if normalize_target:
        target = F.layer_norm(target.permute(0, 2, 3, 1), target.shape[1:2]).permute(0, 3, 1, 2)
    if kind == "smooth_l1":
        loss = F.smooth_l1_loss(pred, target)
    elif kind == "mse":
        loss = F.mse_loss(pred, target)
    else:
        raise ValueError(kind)
    if cosine_weight > 0:
        loss = loss + cosine_weight * (1 - F.cosine_similarity(pred, target, dim=1)).mean()
    return loss
