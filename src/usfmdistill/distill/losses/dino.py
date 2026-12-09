"""DINO image-level loss with fixed prototypes (Sinkhorn-Knopp or centering teacher targets)."""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def sinkhorn_knopp(scores: torch.Tensor, temp: float = 0.05, n_iters: int = 3) -> torch.Tensor:
    """Sinkhorn-Knopp (DINOv2 / SwAV style). scores [N, K] (e.g. cosine) -> probs [N, K].

    Q = exp(scores / temp); alternately normalize over samples (so each prototype receives equal mass
    N/K) and over prototypes. The last step normalizes rows, so each row sums to 1.
    """
    s = scores.float() / temp
    Q = torch.exp(s - s.max()).t()  # [K, N]; global shift cancels in the normalizations
    K, N = Q.shape
    Q = Q / Q.sum()
    for _ in range(n_iters):
        Q = Q / Q.sum(dim=1, keepdim=True).clamp_min(1e-30)
        Q = Q / K
        Q = Q / Q.sum(dim=0, keepdim=True).clamp_min(1e-30)
        Q = Q / N
    return (Q * N).t().contiguous()


class DINOCenter(nn.Module):
    """EMA center over teacher logits [*, K] for the centering option."""

    def __init__(self, num_prototypes: int, momentum: float = 0.9):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("center", torch.zeros(1, num_prototypes))

    @torch.no_grad()
    def update(self, teacher_scores: torch.Tensor) -> None:
        m = teacher_scores.float().reshape(-1, teacher_scores.shape[-1]).mean(0, keepdim=True)
        self.center.mul_(self.momentum).add_(m, alpha=1 - self.momentum)


@torch.no_grad()
def teacher_targets(
    teacher_feats: torch.Tensor,
    prototypes,
    temp: float = 0.05,
    method: str = "sinkhorn",
    center: Optional[DINOCenter] = None,
    n_iters: int = 3,
) -> torch.Tensor:
    """Teacher target distributions. teacher_feats [N, D] -> probs [N, K].

    prototypes: FixedPrototypes. method "sinkhorn" (default) or "center" (needs ``center``; call
    ``center.update(scores)`` is done here AFTER computing targets, i.e. targets use the previous center).
    Pass all teacher global views concatenated along N so Sinkhorn balances over the whole batch.
    """
    scores = prototypes.logits(teacher_feats, 1.0)  # cosine
    if method == "sinkhorn":
        return sinkhorn_knopp(scores, temp, n_iters)
    if method == "center":
        if center is None:
            raise ValueError("method='center' requires a DINOCenter")
        probs = F.softmax((scores - center.center) / temp, dim=-1)
        center.update(scores)
        return probs
    raise ValueError(f"unknown method {method}")


def dino_loss(
    student_logits: Sequence[torch.Tensor],
    teacher_probs: Sequence[torch.Tensor],
    student_temp: float = 0.1,
    same_view_pairs: Optional[Iterable[tuple[int, int]]] = "diag",
) -> torch.Tensor:
    """Cross-entropy between teacher probs and student log-softmax, averaged over view pairs.

    student_logits: list of [B, K] raw scores (cosine to prototypes, temperature 1; divided by
        ``student_temp`` here), one per student view (global views first, then local crops).
    teacher_probs: list of [B, K] (from ``teacher_targets``), one per teacher global view.
    same_view_pairs: (student_idx, teacher_idx) pairs to skip. "diag" (default) skips (i, i) for
        i < len(teacher_probs) as DINO does when student global views are the teacher views;
        None skips nothing.
    Returns scalar: mean over pairs of mean-over-batch CE.
    """
    if same_view_pairs == "diag":
        skip = {(i, i) for i in range(len(teacher_probs))}
    elif same_view_pairs is None:
        skip = set()
    else:
        skip = set(map(tuple, same_view_pairs))
    total, n = 0.0, 0
    for si, s in enumerate(student_logits):
        logp = F.log_softmax(s.float() / student_temp, dim=-1)
        for ti, t in enumerate(teacher_probs):
            if (si, ti) in skip:
                continue
            total = total + (-(t * logp).sum(-1)).mean()
            n += 1
    if n == 0:
        raise ValueError("no student/teacher view pairs to compare")
    return total / n
