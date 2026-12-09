import math

import lightning as L
import torch
import torch.nn as nn

from usfmdistill.distill.layer_mapping import LayerMapping
from usfmdistill.distill.losses import dense_feat_loss, global_cosine_loss, relation_loss
from usfmdistill.models.adapters import StagewiseProjectors, resize_to_grid
from usfmdistill.models.student import build_student
from usfmdistill.models.teacher.usfm import build_usfm_teacher


class DistillModule(L.LightningModule):
    def __init__(self, student="resnet18", pretrained=False, teacher_ckpt="checkpoints/usfm_vitb.pth",
                 teacher_blocks=(3, 5, 7, 11), student_stages=(0, 1, 2, 3), lr=1e-3, weight_decay=0.05,
                 warmup_steps=500, max_steps=None, global_weight=1.0, dense_weights=(1.0, 1.0, 1.0, 1.0),
                 dense_kind="smooth_l1", dense_cosine_weight=0.0, relation_weight=0.0, teacher_arch="pretrain"):
        super().__init__()
        self.save_hyperparameters()
        self.mapping = LayerMapping(tuple(teacher_blocks), tuple(student_stages))
        self.student = build_student(student, pretrained=pretrained)
        self.projectors = StagewiseProjectors(self.student.channels)
        teacher, _ = build_usfm_teacher(teacher_ckpt, arch=teacher_arch)
        self.teacher = teacher  # excluded from checkpoints via on_save_checkpoint / state_dict hook

    # keep teacher out of state_dict (and hence Lightning checkpoints)
    def state_dict(self, *args, **kwargs):
        sd = super().state_dict(*args, **kwargs)
        return type(sd)((k, v) for k, v in sd.items() if not k.startswith("teacher.") and ".teacher." not in k)

    def load_state_dict(self, sd, strict=True, **kw):
        return super().load_state_dict(sd, strict=False, **kw)

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def forward(self, x):
        return self.student(x)

    def training_step(self, batch, batch_idx):
        x = batch
        with torch.no_grad():
            t = self.teacher.forward_intermediates(x, layers=self.mapping.teacher_blocks)
        s = self.student(x)
        # losses in fp32 for stability
        logs = {}
        total = 0.0
        g = self.projectors.glob(s["pooled"]).float()
        lg = global_cosine_loss(g, t["pooled"].float())
        logs["loss/global"] = lg
        total = total + self.hparams.global_weight * lg
        for k, (si, _) in enumerate(self.mapping.pairs()):
            pred = resize_to_grid(self.projectors.dense[si](s["stages"][si])).float()
            ld = dense_feat_loss(pred, t["feats"][k].float(), self.hparams.dense_kind, self.hparams.dense_cosine_weight)
            logs[f"loss/dense{k}"] = ld
            total = total + self.hparams.dense_weights[k] * ld
        if self.hparams.relation_weight > 0:
            sm = resize_to_grid(s["stages"][-1]).float()
            lr_ = relation_loss(sm, t["feats"][-1].float())
            logs["loss/relation"] = lr_
            total = total + self.hparams.relation_weight * lr_
        logs["loss/total"] = total
        self.log_dict(logs, on_step=True, on_epoch=False, prog_bar=False, batch_size=x.shape[0])
        self.log("loss", total, prog_bar=True, on_step=True, batch_size=x.shape[0])
        return total

    def configure_optimizers(self):
        params = [p for p in list(self.student.parameters()) + list(self.projectors.parameters())]
        decay = [p for p in params if p.ndim > 1]
        no_decay = [p for p in params if p.ndim <= 1]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": self.hparams.weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=self.hparams.lr)
        total = self.hparams.max_steps or self.trainer.estimated_stepping_batches
        warm = self.hparams.warmup_steps

        def f(step):
            if step < warm:
                return (step + 1) / warm
            p = (step - warm) / max(1, total - warm)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, f)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
