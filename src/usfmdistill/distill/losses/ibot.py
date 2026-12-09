"""iBOT patch-level loss at masked positions with fixed patch prototypes."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .dino import sinkhorn_knopp


@torch.no_grad()
def ibot_teacher_targets(
    teacher_tokens: torch.Tensor,
    prototypes,
    temp: float = 0.05,
    mask: torch.Tensor | None = None,
    n_iters: int = 3,
) -> torch.Tensor:
    """Sinkhorn teacher patch targets. teacher_tokens [B, D, H, W] -> probs [B, K, H, W].

    If mask [B, H, W] bool is given, Sinkhorn balances over masked tokens only (as DINOv2) and
    unmasked positions are left at 0 (ignored by ``ibot_loss``). With mask=None all tokens are used.
    """
    B, D, H, W = teacher_tokens.shape
    tok = teacher_tokens.permute(0, 2, 3, 1).reshape(-1, D)
    out = torch.zeros(B * H * W, prototypes.num_prototypes, device=tok.device)
    if mask is None:
        out = sinkhorn_knopp(prototypes.logits(tok, 1.0), temp, n_iters)
    else:
        m = mask.reshape(-1)
        if m.any():
            out[m] = sinkhorn_knopp(prototypes.logits(tok[m], 1.0), temp, n_iters)
    return out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()


def ibot_loss(
    student_patch_logits: torch.Tensor,
    teacher_patch_probs: torch.Tensor,
    mask: torch.Tensor,
    student_temp: float = 0.1,
) -> torch.Tensor:
    """Patch CE only at masked positions.

    student_patch_logits [B, K, H, W] raw scores (divided by student_temp here), teacher_patch_probs
    [B, K, H, W], mask [B, H, W] bool (True = masked). Per image the CE is summed over masked patches
    and divided by that image's masked count (iBOT); then averaged over the batch.
    """
    logp = F.log_softmax(student_patch_logits.float() / student_temp, dim=1)
    ce = -(teacher_patch_probs.float() * logp).sum(1)  # [B, H, W]
    m = mask.float()
    per_img = (ce * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1.0)
    return per_img.mean()
