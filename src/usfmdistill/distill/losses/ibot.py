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
    logp = F.log_softmax(student_patch_logits.float() / student_temp, dim=1)
    ce = -(teacher_patch_probs.float() * logp).sum(1)
    m = mask.float()
    per_img = (ce * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1.0)
    return per_img.mean()
