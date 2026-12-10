import torch
import torch.nn as nn


class InputMasker(nn.Module):
    def __init__(self, patch: int = 16, mode: str = "channel", channels: int = 3):
        super().__init__()
        if mode not in ("channel", "patch"):
            raise ValueError(mode)
        self.patch, self.mode = patch, mode
        shape = (channels, 1, 1) if mode == "channel" else (channels, patch, patch)
        self.token = nn.Parameter(torch.zeros(shape))

    def upsample_mask(self, mask: torch.Tensor) -> torch.Tensor:
        p = self.patch
        return mask.repeat_interleave(p, 1).repeat_interleave(p, 2).unsqueeze(1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if mask.shape[-2] * self.patch != x.shape[-2] or mask.shape[-1] * self.patch != x.shape[-1]:
            raise ValueError(f"mask {tuple(mask.shape)} does not tile input {tuple(x.shape)} with patch {self.patch}")
        tok = self.token.to(x.dtype)
        if self.mode == "patch":
            tok = tok.repeat(1, mask.shape[-2], mask.shape[-1])
        return torch.where(self.upsample_mask(mask), tok, x)
