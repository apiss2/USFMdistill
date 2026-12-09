"""Feature-Gradient Driven Coreset Selection (TinyUSFM-derived).

TinyUSFM: embed every image with the teacher, cluster hierarchically (organ, then device), score each
sample from per-sample gradient statistics (stability 1 - sigma/mu and magnitude mu), and within each
fine cluster keep the samples with the best combined rank of quality and closeness to the centroid.

Interpretation used here (the paper's gradients come from USFM's own pretraining, which we do not have):
* level 1 = the manifest ``source`` column (dataset ~ organ/device proxy); level 2 = k-means on the
  teacher's patch-mean feature inside each source.
* gradient statistics = norm of the baseline distillation-loss gradient w.r.t. the last layer of the
  student's global projector, computed for several random augmentations of every image (the spread
  over augmentations plays the role of the spread over training epochs); see ``scripts/select_coreset.py``.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def kmeans(x: torch.Tensor, k: int, iters: int = 25, seed: int = 0):
    """Plain Lloyd k-means (k-means++ init). x [N, D] -> (assign [N], centroids [k, D])."""
    N = x.shape[0]
    k = max(1, min(k, N))
    g = torch.Generator().manual_seed(seed)
    c = x[torch.randint(N, (1,), generator=g)]
    for _ in range(1, k):
        d = torch.cdist(x, c).min(1).values ** 2
        p = d / d.sum() if d.sum() > 0 else torch.full_like(d, 1.0 / N)
        c = torch.cat([c, x[torch.multinomial(p, 1, generator=g)]])
    for _ in range(iters):
        assign = torch.cdist(x, c).argmin(1)
        new = c.clone()
        for j in range(k):
            m = assign == j
            if m.any():
                new[j] = x[m].mean(0)
        if torch.allclose(new, c):
            break
        c = new
    return torch.cdist(x, c).argmin(1), c


def gradient_quality(grad_norms: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    """grad_norms [N, A] (per-sample gradient norm under A augmentations) -> quality [N] in [0, 1].

    s_stb = 1 - sigma/mu (clamped to [0, 1]); s_mag = min-max normalised mu; s = alpha*s_stb + (1-alpha)*s_mag.
    """
    mu = grad_norms.mean(1)
    sigma = grad_norms.std(1, unbiased=False)
    s_stb = (1 - sigma / mu.clamp_min(1e-12)).clamp(0, 1)
    s_mag = (mu - mu.min()) / (mu.max() - mu.min()).clamp_min(1e-12)
    return alpha * s_stb + (1 - alpha) * s_mag


def _rank(v: torch.Tensor) -> torch.Tensor:
    """Rank in [0, 1]; 0 = smallest value."""
    r = torch.empty_like(v, dtype=torch.float)
    r[v.argsort()] = torch.arange(len(v), dtype=torch.float)
    return r / max(1, len(v) - 1)


def select_coreset(feats: torch.Tensor, groups, quality: torch.Tensor, ratio: float = 0.1, cluster_size: int = 50,
                   beta: float = 0.5, seed: int = 0) -> np.ndarray:
    """Pick ~``ratio`` of the samples. Returns sorted indices.

    feats [N, D] teacher features; groups: length-N labels (level 1); quality [N] higher = better.
    Inside each group: k-means with ~N_g/cluster_size clusters; inside each cluster the samples are
    ranked by r = beta * rank(-quality) + (1-beta) * rank(distance to centroid) (lower = better) and the
    best ``ceil(ratio * n)`` are kept.
    """
    feats = F.normalize(feats.float(), dim=-1)
    groups = np.asarray(groups)
    keep = []
    for gi, g in enumerate(sorted(set(groups.tolist()))):
        idx = np.flatnonzero(groups == g)
        fg = feats[idx]
        k = max(1, int(round(len(idx) / cluster_size)))
        assign, cent = kmeans(fg, k, seed=seed + gi)
        dist = (fg - cent[assign]).norm(dim=-1)
        for c in range(cent.shape[0]):
            m = (assign == c).nonzero(as_tuple=True)[0]
            if len(m) == 0:
                continue
            r = beta * _rank(-quality[idx][m]) + (1 - beta) * _rank(dist[m])
            n_keep = max(1, math.ceil(ratio * len(m)))
            keep.append(idx[m[r.argsort()[:n_keep]].numpy()])
    return np.sort(np.concatenate(keep))
