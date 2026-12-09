"""Input-space masking for CNN students (iBOT / BEiT-style masked patches)."""
import torch
import torch.nn as nn


class InputMasker(nn.Module):
    """Replaces every masked ``patch x patch`` pixel block with a learnable mask token.

    mode="channel": token is a per-channel value [3] (broadcast over the 16x16 block). This is the
        direct analogue of BEiT's single learnable mask-token vector, it starts at 0 (= the dataset
        mean after normalization, i.e. the "mean intensity" fill used by TinyUSFM's spatial masking),
        and it cannot encode a spatial pattern the CNN could latch onto.
    mode="patch": token is a full [3, patch, patch] parameter.
    The module lives in DistillModule (not in the student backbone) so it is never exported.
    """

    def __init__(self, patch: int = 16, mode: str = "channel", channels: int = 3):
        super().__init__()
        if mode not in ("channel", "patch"):
            raise ValueError(mode)
        self.patch, self.mode = patch, mode
        shape = (channels, 1, 1) if mode == "channel" else (channels, patch, patch)
        self.token = nn.Parameter(torch.zeros(shape))

    def upsample_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """[B, h, w] bool -> [B, 1, h*p, w*p] bool."""
        p = self.patch
        return mask.repeat_interleave(p, 1).repeat_interleave(p, 2).unsqueeze(1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x [B, C, H, W]; mask [B, H/p, W/p] bool (True = masked). Unmasked pixels are untouched."""
        if mask.shape[-2] * self.patch != x.shape[-2] or mask.shape[-1] * self.patch != x.shape[-1]:
            raise ValueError(f"mask {tuple(mask.shape)} does not tile input {tuple(x.shape)} with patch {self.patch}")
        tok = self.token.to(x.dtype)
        if self.mode == "patch":
            tok = tok.repeat(1, mask.shape[-2], mask.shape[-1])  # [C, H, W]
        return torch.where(self.upsample_mask(mask), tok, x)
