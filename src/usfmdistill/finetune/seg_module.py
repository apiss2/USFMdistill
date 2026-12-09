from __future__ import annotations

import torch
import torch.nn.functional as F

from ..metrics import SegMetrics
from ..models.heads import build_seg_decoder
from .base import FinetuneBase


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Soft Dice over foreground classes (1..C-1), averaged over classes; batch-level sums."""
    n = logits.shape[1]
    p = logits.float().softmax(1)[:, 1:]
    t = F.one_hot(target, n).permute(0, 3, 1, 2)[:, 1:].float()
    inter = (p * t).sum((0, 2, 3))
    den = p.sum((0, 2, 3)) + t.sum((0, 2, 3))
    return (1 - (2 * inter + eps) / (den + eps)).mean()


class SegModule(FinetuneBase):
    monitor = "val/dice"

    def __init__(self, backbone_cfg, num_classes, decoder="upernet", decoder_channels=128, lr=3e-4,
                 weight_decay=0.05, layer_decay=0.8, warmup_steps=100, dice_weight=1.0):
        super().__init__(backbone_cfg, lr, weight_decay, layer_decay, warmup_steps)
        self.decoder = build_seg_decoder(decoder, self.backbone.channels, num_classes, channels=decoder_channels)
        self.num_classes, self.dice_weight = num_classes, dice_weight
        self._metrics: SegMetrics | None = None

    def head_modules(self):
        return [self.decoder]

    def forward(self, x):
        return self.decoder(self.backbone(x)["stages"], x.shape[-2:])

    def training_step(self, batch, _):
        x, y = batch
        logits = self(x)
        ce = F.cross_entropy(logits.float(), y)
        dl = dice_loss(logits, y)
        loss = ce + self.dice_weight * dl
        self.log_dict({"train/loss": loss, "train/ce": ce, "train/dice_loss": dl}, on_step=True, on_epoch=False)
        return loss

    def _eval_step(self, batch):
        if self._metrics is None:
            self._metrics = SegMetrics(self.num_classes)
        x, y = batch
        self._metrics.update(self(x).argmax(1).cpu().numpy(), y.cpu().numpy())

    def _eval_end(self, prefix):
        m = self._metrics.compute()
        self._metrics = None
        for k, v in m.items():
            self.log(f"{prefix}/{k}", v, prog_bar=(k == "dice"))
        return m

    def validation_step(self, batch, _):
        self._eval_step(batch)

    def on_validation_epoch_end(self):
        m = self._eval_end("val")
        self._track_best(m, m["dice"])

    def test_step(self, batch, _):
        self._eval_step(batch)

    def on_test_epoch_end(self):
        self.test_result = self._eval_end("test")
