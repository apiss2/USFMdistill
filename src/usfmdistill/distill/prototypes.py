from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FixedPrototypes(nn.Module):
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
        x = x.float()
        if x.ndim == 4:
            x = F.normalize(x, dim=1)
            return torch.einsum("bdhw,kd->bkhw", x, self.prototypes) / temp
        x = F.normalize(x, dim=-1)
        return (x @ self.prototypes.t()) / temp

    @classmethod
    def load_pair(cls, path: str) -> tuple[FixedPrototypes, FixedPrototypes, dict]:
        d = torch.load(path, map_location="cpu", weights_only=False)
        return cls(d["img"]), cls(d["patch"]), d.get("meta", {})


def final_normed_tokens(teacher, last_feat: torch.Tensor) -> torch.Tensor:
    B, C, H, W = last_feat.shape
    t = last_feat.flatten(2).transpose(1, 2)
    norm = teacher.fc_norm if getattr(teacher, "fc_norm", None) is not None else teacher.norm
    t = norm(t)
    return t.transpose(1, 2).reshape(B, C, H, W)
