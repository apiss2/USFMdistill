from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def kmeans(x: torch.Tensor, k: int, iters: int = 25, seed: int = 0):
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
    mu = grad_norms.mean(1)
    sigma = grad_norms.std(1, unbiased=False)
    s_stb = (1 - sigma / mu.clamp_min(1e-12)).clamp(0, 1)
    s_mag = (mu - mu.min()) / (mu.max() - mu.min()).clamp_min(1e-12)
    return alpha * s_stb + (1 - alpha) * s_mag


def _rank(v: torch.Tensor) -> torch.Tensor:
    r = torch.empty_like(v, dtype=torch.float)
    r[v.argsort()] = torch.arange(len(v), dtype=torch.float)
    return r / max(1, len(v) - 1)


def select_coreset(
    feats: torch.Tensor,
    groups,
    quality: torch.Tensor,
    ratio: float = 0.1,
    cluster_size: int = 50,
    beta: float = 0.5,
    seed: int = 0,
) -> np.ndarray:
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
