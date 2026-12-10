import torch.nn.functional as F

from .dense_feat import layer_norm_map


def masked_feature_loss(pred, target, mask, kind="smooth_l1", normalize_target=True):
    if normalize_target:
        target = layer_norm_map(target)
    err = (
        F.smooth_l1_loss(pred, target, reduction="none")
        if kind == "smooth_l1"
        else F.mse_loss(pred, target, reduction="none")
    )
    err = err.mean(1)
    m = mask.to(err.dtype)
    cnt = m.sum((1, 2))
    per_img = (err * m).sum((1, 2)) / cnt.clamp_min(1.0)
    return per_img, cnt > 0
