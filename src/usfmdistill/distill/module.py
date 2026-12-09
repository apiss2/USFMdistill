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
                 dense_kind="smooth_l1", dense_cosine_weight=0.0, relation_weight=0.0, teacher_arch="pretrain",
                 backbone_lr_mult=None, freeze_backbone_steps=None, global_target="mean_patch"):
        super().__init__()
        # pretrained students: gentle backbone LR + projector-only warmup (safe defaults)
        if backbone_lr_mult is None:
            backbone_lr_mult = 0.1 if pretrained else 1.0
        if freeze_backbone_steps is None:
            freeze_backbone_steps = 300 if pretrained else 0
        if global_target not in ("cls", "mean_patch"):
            raise ValueError(global_target)
        self.save_hyperparameters()
        self.hparams.backbone_lr_mult = backbone_lr_mult
        self.hparams.freeze_backbone_steps = freeze_backbone_steps
        self._frozen = False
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
        if self._frozen:
            self.student.eval()  # keep BN running stats fixed while the backbone is frozen
        return self

    def _set_frozen(self, frozen: bool):
        self._frozen = frozen
        for p in self.student.parameters():
            p.requires_grad_(not frozen)
        if self.training:
            self.student.train(not frozen)

    def update_freeze(self, step: int):
        """Backbone is frozen for the first `freeze_backbone_steps` optimizer steps."""
        want = step < self.hparams.freeze_backbone_steps
        if want != self._frozen:
            self._set_frozen(want)

    def on_train_start(self):
        self.update_freeze(self.global_step)

    def on_train_batch_start(self, batch, batch_idx):
        self.update_freeze(self.global_step)

    def forward(self, x):
        return self.student(x)

    def training_step(self, batch, batch_idx):
        x = batch
        with torch.no_grad():
            t = self.teacher.forward_intermediates(x, layers=self.mapping.teacher_blocks)
        with torch.set_grad_enabled(not self._frozen):
            s = self.student(x)
        # losses in fp32 for stability
        logs = {}
        total = 0.0
        g = self.projectors.glob(s["pooled"]).float()
        gt = t["cls"] if self.hparams.global_target == "cls" else t["mean_patch"]
        lg = global_cosine_loss(g, gt.float())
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
        def split(params):
            params = list(params)
            return ([p for p in params if p.ndim > 1], [p for p in params if p.ndim <= 1])

        wd = self.hparams.weight_decay
        lr = self.hparams.lr
        bb_lr = lr * self.hparams.backbone_lr_mult
        bd, bn = split(self.student.parameters())
        pd, pn = split(self.projectors.parameters())
        groups = [
            {"params": bd, "weight_decay": wd, "lr": bb_lr, "name": "backbone_decay"},
            {"params": bn, "weight_decay": 0.0, "lr": bb_lr, "name": "backbone_nodecay"},
            {"params": pd, "weight_decay": wd, "lr": lr, "name": "proj_decay"},
            {"params": pn, "weight_decay": 0.0, "lr": lr, "name": "proj_nodecay"},
        ]
        opt = torch.optim.AdamW(groups)
        total = self.hparams.max_steps or self.trainer.estimated_stepping_batches
        warm = max(1, self.hparams.warmup_steps)
        freeze = self.hparams.freeze_backbone_steps

        def make(start):
            # linear warmup over `warm` steps beginning at `start`, then cosine to 0 at `total`
            def f(step):
                if step < start:
                    return 0.0  # backbone frozen (no grads) until `start`
                if step - start < warm:
                    return (step - start + 1) / warm
                p = (step - start - warm) / max(1, total - start - warm)
                return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
            return f

        proj_f, bb_f = make(0), make(freeze)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, [bb_f, bb_f, proj_f, proj_f])
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
