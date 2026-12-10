from __future__ import annotations

import torch
import torch.nn.functional as F

from ..metrics import cls_metrics
from ..models.heads import ClsHead
from .base import FinetuneBase


class ClsModule(FinetuneBase):
    monitor = "val/acc"

    def __init__(
        self,
        backbone_cfg,
        num_classes,
        lr=3e-4,
        weight_decay=0.05,
        layer_decay=0.8,
        warmup_steps=100,
        head_hidden=0,
        head_dropout=0.1,
        label_smoothing=0.0,
    ):
        super().__init__(backbone_cfg, lr, weight_decay, layer_decay, warmup_steps)
        self.head = ClsHead(self.backbone.num_features, num_classes, head_hidden, head_dropout)
        self.num_classes, self.label_smoothing = num_classes, label_smoothing
        self._buf: list[tuple[torch.Tensor, torch.Tensor]] = []

    def head_modules(self):
        return [self.head]

    def forward(self, x):
        return self.head(self.backbone(x))

    def training_step(self, batch, _):
        x, y = batch
        loss = F.cross_entropy(self(x), y, label_smoothing=self.label_smoothing)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=False)
        return loss

    def _eval_step(self, batch):
        x, y = batch
        logits = self(x).float()
        self._buf.append((logits.softmax(1).cpu(), y.cpu()))

    def _eval_end(self, prefix):
        probs = torch.cat([p for p, _ in self._buf]).numpy()
        tgt = torch.cat([t for _, t in self._buf]).numpy()
        self._buf = []
        m = cls_metrics(probs, tgt)
        for k, v in m.items():
            self.log(f"{prefix}/{k}", v, prog_bar=(k == "acc"))
        return m

    def validation_step(self, batch, _):
        self._eval_step(batch)

    def on_validation_epoch_end(self):
        m = self._eval_end("val")
        self._track_best(m, m["acc"])

    def test_step(self, batch, _):
        self._eval_step(batch)

    def on_test_epoch_end(self):
        self.test_result = self._eval_end("test")
