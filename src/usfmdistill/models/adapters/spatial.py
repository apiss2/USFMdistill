import torch
import torch.nn.functional as F


def resize_to_grid(x: torch.Tensor, grid: tuple[int, int] = (14, 14)) -> torch.Tensor:
    """Resize [B,C,H,W] to the teacher grid: adaptive avg-pool if larger, bilinear if smaller."""
    h, w = x.shape[-2:]
    if (h, w) == tuple(grid):
        return x
    if h >= grid[0] and w >= grid[1]:
        return F.adaptive_avg_pool2d(x, grid)
    return F.interpolate(x, size=grid, mode="bilinear", align_corners=False)


def tokens_to_map(t: torch.Tensor, grid: tuple[int, int] = (14, 14)) -> torch.Tensor:
    """[B, N, C] (patch tokens only, no cls) -> [B, C, H, W]."""
    B, N, C = t.shape
    assert N == grid[0] * grid[1], (N, grid)
    return t.transpose(1, 2).reshape(B, C, *grid)


def map_to_tokens(x: torch.Tensor) -> torch.Tensor:
    """[B, C, H, W] -> [B, H*W, C]."""
    return x.flatten(2).transpose(1, 2)
