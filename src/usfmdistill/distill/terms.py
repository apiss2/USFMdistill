"""Pluggable distillation loss terms and the shared per-step context.

A term is an ``nn.Module`` (it may own parameters such as DINO heads) with a ``name`` and a ``weight``.
``term(ctx)`` returns ``{log_name: (loss, weight)}``; DistillModule logs ``loss/<log_name>`` for every
entry and adds ``weight * loss`` to the total. Terms declare what they need (``needs_*``) so the module
only runs the extra forward passes that are required.

All tensors in the context are batched view-major over the global views: index ``v * B + b`` is
image ``b`` seen in global view ``v`` (``ctx.Vg`` views, ``ctx.B`` images).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from usfmdistill.distill.losses.dense_feat import dense_feat_loss, layer_norm_map
from usfmdistill.distill.losses.frequency import frequency_domain_loss
from usfmdistill.distill.losses.global_feat import global_cosine_loss
from usfmdistill.distill.losses.masked import masked_feature_loss
from usfmdistill.distill.losses.relation import relation_loss
from usfmdistill.models.adapters import resize_to_grid


class DistillContext:
    """Everything a term may read for one training step (teacher outputs are detached)."""

    def __init__(self, module, B, Vg, t, s, mask=None, s_local=None, s_freq=None, sample_w=None, layer_w=None,
                 tokens_fn=None):
        self.module, self.B, self.Vg = module, B, Vg
        self.t = t                    # teacher outputs on the unmasked global views (feats, cls, mean_patch, ...)
        self.s = s                    # student outputs on the (possibly masked) global views
        self.mask = mask              # bool [Vg*B, 14, 14] or None; True = masked
        self.s_local = s_local        # student outputs on local views [Vl*B] or None
        self.s_freq = s_freq          # student outputs on the frequency-masked global views or None
        self.sample_w = sample_w      # [Vg*B] or None (dynamic consistency weights)
        self.layer_w = layer_w        # [Vg*B, L] or None
        self._tokens_fn, self._cache = tokens_fn, {}

    @property
    def mapping(self):
        return self.module.mapping

    def _cached(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    @property
    def tokens(self):
        """Teacher final-normed patch tokens [Vg*B, C, 14, 14] (needs the last block to be requested)."""
        return self._cached("tokens", self._tokens_fn)

    @property
    def global_emb(self):
        """Student global projector output [Vg*B, 768] (shared by the global and KoLeo terms)."""
        return self._cached("gemb", lambda: self.module.projectors.glob(self.s["pooled"]).float())

    def dense_pred_from(self, s, k):
        si = self.mapping.student_stages[k]
        return resize_to_grid(self.module.projectors.dense[si](s["stages"][si])).float()

    def dense_pred(self, k):
        """Projected + resized student map for the k-th (student stage, teacher block) pair."""
        return self._cached(("dense", k), lambda: self.dense_pred_from(self.s, k))

    def lw(self, k=None):
        """Per-sample multiplicative weight for mapped layer k (None when weighting is off)."""
        w = self.sample_w
        if k is not None and self.layer_w is not None:
            w = self.layer_w[:, k] if w is None else w * self.layer_w[:, k]
        return w


def wmean(per_sample, w=None):
    return per_sample.mean() if w is None else (per_sample * w).mean()


class LossTerm(nn.Module):
    name = "term"
    needs_mask = needs_local = needs_freq = needs_tokens = False

    def __init__(self, weight: float = 1.0):
        super().__init__()
        self.weight = float(weight)

    def forward(self, ctx: DistillContext) -> dict:
        raise NotImplementedError


class GlobalTerm(LossTerm):
    name = "global"

    def __init__(self, weight=1.0, target="mean_patch"):
        super().__init__(weight)
        if target not in ("cls", "mean_patch"):
            raise ValueError(target)
        self.target = target

    def forward(self, ctx):
        gt = ctx.t[self.target].float()
        if ctx.lw() is None:
            loss = global_cosine_loss(ctx.global_emb, gt)
        else:
            loss = wmean(1 - torch.nn.functional.cosine_similarity(ctx.global_emb, gt, dim=-1), ctx.lw())
        return {"global": (loss, self.weight)}


class DenseTerm(LossTerm):
    name = "dense"

    def __init__(self, weights=(1.0, 1.0, 1.0, 1.0), kind="smooth_l1", cosine_weight=0.0):
        super().__init__(1.0)
        self.weights, self.kind, self.cosine_weight = tuple(weights), kind, cosine_weight

    def forward(self, ctx):
        out = {}
        for k in range(len(ctx.mapping.pairs())):
            pred, tgt = ctx.dense_pred(k), ctx.t["feats"][k].float()
            w = ctx.lw(k)
            if w is None:
                ld = dense_feat_loss(pred, tgt, self.kind, self.cosine_weight)
            else:
                ld = wmean(dense_feat_loss(pred, tgt, self.kind, self.cosine_weight, reduction="none"), w)
            out[f"dense{k}"] = (ld, self.weights[k])
        return out


class RelationTerm(LossTerm):
    name = "relation"

    def forward(self, ctx):
        sm = resize_to_grid(ctx.s["stages"][-1]).float()
        return {"relation": (relation_loss(sm, ctx.t["feats"][-1].float()), self.weight)}


class DSMIMSpatialTerm(LossTerm):
    """Domain-Separated MIM, spatial branch: masked-input student regresses the teacher's features of the
    unmasked image at the masked patches only."""
    name = "ds_mim_spatial"
    needs_mask = True

    def __init__(self, weight=1.0, layers=None, kind="smooth_l1"):
        super().__init__(weight)
        self.layers, self.kind = layers, kind

    def forward(self, ctx):
        ks = self.layers if self.layers is not None else range(len(ctx.mapping.pairs()))
        total, n_img = 0.0, None
        for k in ks:
            per_img, has = masked_feature_loss(ctx.dense_pred(k), ctx.t["feats"][k].float(), ctx.mask, self.kind)
            w = ctx.lw(k)
            num = per_img if w is None else per_img * w
            denom = has.sum().clamp_min(1)  # average over images that actually have masked patches
            total = total + num.sum() / denom
        return {"ds_mim_spatial": (total / len(list(ks)), self.weight)}


class DSMIMFreqTerm(LossTerm):
    """Domain-Separated MIM, frequency branch: the student sees a frequency-band-stopped view and must
    predict the clean teacher features, scored both on the map itself and in its Fourier domain."""
    name = "ds_mim_freq"
    needs_freq = True

    def __init__(self, weight=1.0, layers=None, fft_weight=1.0, amp_weight=1.0, phase_weight=1.0, kind="smooth_l1",
                 ratio=0.4, n_bands=7, keep_center=10):
        super().__init__(weight)
        self.layers, self.kind, self.fft_weight = layers, kind, fft_weight
        self.amp_weight, self.phase_weight = amp_weight, phase_weight
        self.freq_cfg = dict(ratio=ratio, n_bands=n_bands, keep_center=keep_center)

    def forward(self, ctx):
        ks = list(self.layers if self.layers is not None else range(len(ctx.mapping.pairs())))
        sp = fft = 0.0
        for k in ks:
            pred, tgt = ctx.dense_pred_from(ctx.s_freq, k), ctx.t["feats"][k].float()
            w = ctx.lw(k)
            sp = sp + wmean(dense_feat_loss(pred, tgt, self.kind, reduction="none"), w)
            fft = fft + wmean(frequency_domain_loss(pred, tgt, self.amp_weight, self.phase_weight), w)
        return {"ds_mim_freq": (sp / len(ks), self.weight), "ds_mim_fft": (fft / len(ks), self.weight * self.fft_weight)}
