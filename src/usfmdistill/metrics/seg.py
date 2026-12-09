from __future__ import annotations

import numpy as np
from scipy import ndimage


def dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Binary masks. Returns (nan, nan) when both are empty."""
    p, g = pred.astype(bool), gt.astype(bool)
    inter = float((p & g).sum())
    sp, sg = float(p.sum()), float(g.sum())
    if sp + sg == 0:
        return float("nan"), float("nan")
    return 2 * inter / (sp + sg), inter / (sp + sg - inter)


def _surface(m: np.ndarray) -> np.ndarray:
    return m & ~ndimage.binary_erosion(m, structure=ndimage.generate_binary_structure(2, 1), border_value=0)


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """95th-percentile Hausdorff distance in pixels. nan if both empty; image diagonal if only one is."""
    p, g = pred.astype(bool), gt.astype(bool)
    if not p.any() and not g.any():
        return float("nan")
    if not p.any() or not g.any():
        return float(np.hypot(*p.shape))
    sp, sg = _surface(p), _surface(g)
    d_to_g = ndimage.distance_transform_edt(~sg)
    d_to_p = ndimage.distance_transform_edt(~sp)
    return float(np.percentile(np.concatenate([d_to_g[sp], d_to_p[sg]]), 95))


class SegMetrics:
    """Per-image, per-foreground-class Dice/IoU/HD95, averaged over classes then images.

    Image/class pairs where both prediction and GT are empty are skipped.
    """

    def __init__(self, num_classes: int, hd: bool = True):
        self.n, self.hd = num_classes, hd
        self.rows: list[tuple[float, float, float]] = []

    def update(self, pred: np.ndarray, gt: np.ndarray):
        """pred, gt: integer arrays [B, H, W]."""
        for p, g in zip(pred, gt):
            d, i, h = [], [], []
            for c in range(1, self.n):
                dc, ic = dice_iou(p == c, g == c)
                if np.isnan(dc):
                    continue
                d.append(dc), i.append(ic)
                if self.hd:
                    h.append(hd95(p == c, g == c))
            if d:
                self.rows.append((np.mean(d), np.mean(i), np.mean(h) if h else float("nan")))

    def compute(self) -> dict:
        a = np.array(self.rows) if self.rows else np.full((1, 3), np.nan)
        return {"dice": float(np.nanmean(a[:, 0])), "iou": float(np.nanmean(a[:, 1])), "hd95": float(np.nanmean(a[:, 2]))}
