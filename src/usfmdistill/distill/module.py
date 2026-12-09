import math

import lightning as L
import torch
import torch.nn as nn

from usfmdistill.distill.layer_mapping import LayerMapping
from usfmdistill.distill.losses.frequency import frequency_mask
from usfmdistill.distill.term_registry import build_terms
from usfmdistill.distill.terms import DistillContext
from usfmdistill.distill.weighting import ConsistencyWeighter
from usfmdistill.models.adapters import InputMasker, StagewiseProjectors
from usfmdistill.models.student import build_student
from usfmdistill.models.teacher.usfm import build_usfm_teacher


def normalize_batch(batch) -> dict:
    """Batch contract -> dict. A plain tensor [B,3,H,W] (or [B,Vg,3,H,W] dict entry) means Vg=1.

    Contract: {"global": [B,Vg,3,224,224], optional "local": [B,Vl,3,96,96],
    optional "mask": bool [B,Vg,14,14] (True = masked)}.
    """
    if torch.is_tensor(batch):
        return {"global": batch.unsqueeze(1)}
    batch = dict(batch)
    if batch["global"].ndim == 4:
        batch["global"] = batch["global"].unsqueeze(1)
        if "mask" in batch and batch["mask"].ndim == 3:
            batch["mask"] = batch["mask"].unsqueeze(1)
    return batch


def batch_size(batch) -> int:
    return batch.shape[0] if torch.is_tensor(batch) else batch["global"].shape[0]


def _views(x):  # [B, V, ...] -> [V*B, ...] (view-major)
    return x.transpose(0, 1).reshape(x.shape[0] * x.shape[1], *x.shape[2:])


class DistillModule(L.LightningModule):
    def __init__(self, student="resnet18", pretrained=False, teacher_ckpt="checkpoints/usfm_vitb.pth",
                 teacher_blocks=(3, 5, 7, 11), student_stages=(0, 1, 2, 3), lr=1e-3, weight_decay=0.05,
                 warmup_steps=500, max_steps=None, global_weight=1.0, dense_weights=(1.0, 1.0, 1.0, 1.0),
                 dense_kind="smooth_l1", dense_cosine_weight=0.0, relation_weight=0.0, teacher_arch="pretrain",
                 backbone_lr_mult=None, freeze_backbone_steps=None, global_target="mean_patch",
                 terms=None, masking=None, weighting=None):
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
        # pluggable loss terms (baseline global/dense/relation + any of `terms`)
        self.terms = build_terms(
            channels=self.student.channels, global_weight=global_weight, global_target=global_target,
            dense_weights=dense_weights, dense_kind=dense_kind, dense_cosine_weight=dense_cosine_weight,
            relation_weight=relation_weight, terms=terms)
        masking = dict(masking or {})
        # learnable mask token for masked-input terms; not part of the exported backbone
        self.input_masker = InputMasker(16, masking.get("token", "channel")) if self._any("needs_mask") else None
        freq = self.terms["ds_mim_freq"] if "ds_mim_freq" in self.terms else None
        self.freq_cfg = freq.freq_cfg if freq is not None else dict(ratio=0.4, n_bands=7, keep_center=10)
        wcfg = dict(weighting or {})
        self.weighter = ConsistencyWeighter(**{k: v for k, v in wcfg.items() if k != "enabled"}) if wcfg.pop("enabled", False) else None
        self._extra_blocks = []
        if self._any("needs_tokens") and (len(self.teacher.blocks) - 1) not in self.mapping.teacher_blocks:
            self._extra_blocks = [len(self.teacher.blocks) - 1]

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

    def _any(self, attr):
        return any(getattr(t, attr) for t in self.terms.values())

    def _teacher_forward(self, x, layers):
        with torch.no_grad():
            return self.teacher.forward_intermediates(x, layers=layers)

    def training_step(self, batch, batch_idx):
        batch = normalize_batch(batch)
        B, Vg = batch["global"].shape[:2]
        xg = _views(batch["global"])
        need_freq = self._any("needs_freq")
        # teacher: unmasked global views, blocks needed by the mapping (+ last block for final tokens)
        layers = tuple(self.mapping.teacher_blocks) + tuple(self._extra_blocks)
        t = self._teacher_forward(xg, layers)
        mask = xs = None
        if self.input_masker is not None:
            if "mask" not in batch:
                raise ValueError("masking-based loss terms are enabled but the batch has no 'mask'")
            mask = _views(batch["mask"])
            xs = self.input_masker(xg, mask)
        x_stu = xg if xs is None else xs
        xf = None
        if need_freq or (self.weighter is not None and self.weighter.source == "perturb"):
            with torch.no_grad():
                xf = frequency_mask(xg, **self.freq_cfg)
        sample_w = layer_w = None
        logs = {}
        if self.weighter is not None:
            nL = len(self.mapping.teacher_blocks)
            ref = None
            if self.weighter.source == "perturb":
                ref = self._teacher_forward(xf, tuple(self.mapping.teacher_blocks))["feats"]
            sample_w, layer_w, wstats = self.weighter(t["feats"][:nL], ref, Vg)
            logs.update(wstats)
        with torch.set_grad_enabled(not self._frozen):
            s = self.student(x_stu)
            s_local = s_freq = None
            if "local" in batch and self._any("needs_local"):
                s_local = self.student(_views(batch["local"]))
            if need_freq:
                s_freq = self.student(xf)

        def tokens():
            from usfmdistill.distill.prototypes import final_normed_tokens
            return final_normed_tokens(self.teacher, t["feats"][layers.index(len(self.teacher.blocks) - 1)])

        ctx = DistillContext(self, B, Vg, t, s, mask, s_local, s_freq, sample_w, layer_w, tokens_fn=tokens)
        # losses in fp32 for stability
        total = 0.0
        for term in self.terms.values():
            for name, (loss, w) in term(ctx).items():
                logs[f"loss/{name}"] = loss
                total = total + w * loss
        logs["loss/total"] = total
        self.log_dict(logs, on_step=True, on_epoch=False, prog_bar=False, batch_size=B)
        self.log("loss", total, prog_bar=True, on_step=True, batch_size=B)
        return total

    def configure_optimizers(self):
        def split(params):
            params = list(params)
            return ([p for p in params if p.ndim > 1], [p for p in params if p.ndim <= 1])

        wd = self.hparams.weight_decay
        lr = self.hparams.lr
        bb_lr = lr * self.hparams.backbone_lr_mult
        bd, bn = split(self.student.parameters())
        extra = list(self.terms.parameters()) + (list(self.input_masker.parameters()) if self.input_masker is not None else [])
        pd, pn = split(list(self.projectors.parameters()) + extra)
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
