"""Shared LightningModule plumbing: layer-decayed AdamW + linear warmup / cosine schedule."""
from __future__ import annotations

import math

import lightning as L
import torch

from ..models.backbones import build_backbone
from .param_groups import build_param_groups


def warmup_cosine(step: int, warmup: int, total: int, min_ratio: float = 0.0) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


class FinetuneBase(L.LightningModule):
    monitor = "val/score"

    def __init__(self, backbone_cfg: dict, lr: float, weight_decay: float, layer_decay: float, warmup_steps: int):
        super().__init__()
        self.backbone = build_backbone(backbone_cfg)
        self.hp = dict(lr=lr, weight_decay=weight_decay, layer_decay=layer_decay, warmup_steps=warmup_steps)
        self.best_val: dict | None = None
        self.test_result: dict | None = None

    def head_modules(self) -> list[torch.nn.Module]:
        raise NotImplementedError

    def configure_optimizers(self):
        h = self.hp
        groups = build_param_groups(self.backbone, self.head_modules(), h["lr"], h["weight_decay"], h["layer_decay"])
        opt = torch.optim.AdamW(groups, lr=h["lr"], betas=(0.9, 0.999))
        total = int(self.trainer.estimated_stepping_batches)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, h["warmup_steps"], total))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    def _track_best(self, metrics: dict, score: float):
        if self.trainer.sanity_checking:
            return
        if self.best_val is None or score > self.best_val["score"]:
            self.best_val = {"score": score, "epoch": self.current_epoch, **metrics}
