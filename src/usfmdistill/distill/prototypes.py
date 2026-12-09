"""Fixed (frozen) prototypes for DINO / iBOT style distillation from USFM.

USFM has no DINO/iBOT prototype head, so prototypes are built offline by spherical k-means on
teacher features (see ``scripts/build_prototypes.py``) and kept fixed.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FixedPrototypes(nn.Module):
    """Holds L2-normalized prototypes ``C`` [K, D] as a buffer; ``logits = cos(x, C) / temp``."""

    def __init__(self, prototypes: torch.Tensor):
        super().__init__()
        self.register_buffer("prototypes", F.normalize(prototypes.float(), dim=-1), persistent=False)

    @property
    def num_prototypes(self) -> int:
        return self.prototypes.shape[0]

    @property
    def dim(self) -> int:
        return self.prototypes.shape[1]

    def logits(self, x: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
        """cosine(x, C) / temp.

        x: [N, D] -> [N, K]; [B, N, D] -> [B, N, K]; 4D maps [B, D, H, W] -> [B, K, H, W].
        x need not be normalized (it is L2-normalized here). Computed in fp32.
        """
        x = x.float()
        if x.ndim == 4:
            x = F.normalize(x, dim=1)
            return torch.einsum("bdhw,kd->bkhw", x, self.prototypes) / temp
        x = F.normalize(x, dim=-1)
        return (x @ self.prototypes.t()) / temp

    @classmethod
    def load_pair(cls, path: str) -> tuple["FixedPrototypes", "FixedPrototypes", dict]:
        """Load checkpoints/prototypes_usfm.pt -> (image-level, patch-level, meta)."""
        d = torch.load(path, map_location="cpu", weights_only=False)
        return cls(d["img"]), cls(d["patch"]), d.get("meta", {})


def final_normed_tokens(teacher, last_feat: torch.Tensor) -> torch.Tensor:
    """Final-normed patch tokens of the USFM teacher as a map.

    ``forward_intermediates`` returns raw block outputs; for the ``pretrain`` arch the final
    ``norm`` is a LayerNorm applied to patch tokens, so request block 11 (the last) and call this
    on ``feats[-1]`` ([B, C, H, W]). Returns [B, C, H, W].
    """
    B, C, H, W = last_feat.shape
    t = last_feat.flatten(2).transpose(1, 2)
    norm = teacher.fc_norm if getattr(teacher, "fc_norm", None) is not None else teacher.norm
    t = norm(t)
    return t.transpose(1, 2).reshape(B, C, H, W)
