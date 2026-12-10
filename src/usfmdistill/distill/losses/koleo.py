import torch
import torch.nn.functional as F


def koleo_loss(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x = F.normalize(x.float(), dim=-1)
    dots = x @ x.t()
    dots.fill_diagonal_(-2.0)
    nn_idx = dots.argmax(dim=1)
    d = F.pairwise_distance(x, x[nn_idx], eps=1e-6)
    return -torch.log(d + eps).mean()
