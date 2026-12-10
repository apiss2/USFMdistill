import torch
import torch.nn.functional as F


def gram_loss(student_map: torch.Tensor, teacher_map: torch.Tensor) -> torch.Tensor:
    if student_map.shape[-2:] != teacher_map.shape[-2:]:
        student_map = F.interpolate(
            student_map.float(), size=teacher_map.shape[-2:], mode="bilinear", align_corners=False
        )
    s = F.normalize(student_map.float().flatten(2), dim=1)
    t = F.normalize(teacher_map.detach().float().flatten(2), dim=1)
    gs = s.transpose(1, 2) @ s
    gt = t.transpose(1, 2) @ t
    return F.mse_loss(gs, gt)
