"""Gram anchoring (DINOv3): match patch-patch similarity structure of student and teacher."""
import torch
import torch.nn.functional as F


def gram_loss(student_map: torch.Tensor, teacher_map: torch.Tensor) -> torch.Tensor:
    """MSE between Gram matrices of L2-normalized patch features.

    student_map, teacher_map: [B, C, H, W] (student already projected to the teacher dim at the
    same grid; if sizes differ the student is bilinearly resized to the teacher grid). Features are
    L2-normalized per patch over channels, G = X X^T [B, N, N]. The teacher is detached. For the
    teacher's final-normed tokens use ``prototypes.final_normed_tokens`` and pass that as teacher_map.
    """
    if student_map.shape[-2:] != teacher_map.shape[-2:]:
        student_map = F.interpolate(student_map.float(), size=teacher_map.shape[-2:], mode="bilinear", align_corners=False)
    s = F.normalize(student_map.float().flatten(2), dim=1)  # [B, C, N]
    t = F.normalize(teacher_map.detach().float().flatten(2), dim=1)
    gs = s.transpose(1, 2) @ s
    gt = t.transpose(1, 2) @ t
    return F.mse_loss(gs, gt)
