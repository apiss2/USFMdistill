from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def sinkhorn_knopp(scores: torch.Tensor, temp: float = 0.05, n_iters: int = 3) -> torch.Tensor:
    s = scores.float() / temp
    Q = torch.exp(s - s.max()).t()
    K, N = Q.shape
    Q = Q / Q.sum()
    for _ in range(n_iters):
        Q = Q / Q.sum(dim=1, keepdim=True).clamp_min(1e-30)
        Q = Q / K
        Q = Q / Q.sum(dim=0, keepdim=True).clamp_min(1e-30)
        Q = Q / N
    return (Q * N).t().contiguous()


class DINOCenter(nn.Module):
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
    center: DINOCenter | None = None,
    n_iters: int = 3,
) -> torch.Tensor:
    scores = prototypes.logits(teacher_feats, 1.0)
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
    same_view_pairs: Iterable[tuple[int, int]] | None = "diag",
) -> torch.Tensor:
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
