"""Consistency-Driven Dynamic Distillation weights (TinyUSFM-derived).

TinyUSFM weights the distillation loss of a sample by how consistent the teacher's deep features are
under two perturbed views: s = (cos(h_a, h_b) + 1) / 2 in [0, 1]. Here:

* sample weight  - consistency of the deepest mapped teacher block, per sample.
* layer weight   - consistency of every mapped teacher block, per (sample, layer).
Consistency comes from either
* ``source="perturb"``: clean view vs. a perturbed view of the same image (the frequency-masked view),
* ``source="views"``: agreement between the teacher's features on the Vg global crops (needs Vg >= 2).
Raw scores are sharpened (``** sharpness``), clamped to [floor, 1], normalised to mean 1 over the batch
(so the loss scale is preserved) and finally clamped to ``ceil``. Weights carry no gradient.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _tokens_ln(f):  # [B, C, H, W] -> layer-normed tokens [B, N, C]
    return F.layer_norm(f.float().flatten(2).transpose(1, 2), f.shape[1:2])


def consistency_from_maps(a, b):
    """Per-sample consistency in [0, 1] between two aligned feature maps (same geometry).

    (cos + 1) / 2 per patch on layer-normed tokens, averaged over patches. a, b: [B, C, H, W] -> [B].
    """
    cos = F.cosine_similarity(_tokens_ln(a), _tokens_ln(b), dim=-1)
    return ((cos + 1) / 2).mean(1)


def consistency_from_pooled(a, b):
    """Same, for feature maps of different crops: cosine of the spatially pooled layer-normed tokens."""
    cos = F.cosine_similarity(_tokens_ln(a).mean(1), _tokens_ln(b).mean(1), dim=-1)
    return (cos + 1) / 2


class ConsistencyWeighter:
    def __init__(self, source="perturb", levels=("sample", "layer"), floor=0.2, ceil=3.0, sharpness=1.0,
                 normalize=True):
        if source not in ("perturb", "views"):
            raise ValueError(source)
        self.source, self.levels = source, tuple(levels)
        self.floor, self.ceil, self.sharpness, self.normalize = floor, ceil, sharpness, normalize

    def _shape(self, s):
        w = s.detach().float().clamp(0, 1) ** self.sharpness
        w = w.clamp(self.floor, 1.0)
        if self.normalize:
            w = w / w.mean().clamp_min(1e-8)
        return w.clamp(max=self.ceil)

    @torch.no_grad()
    def __call__(self, teacher_feats, ref_feats, n_views=1):
        """teacher_feats: list (per mapped block) of clean-view maps [Vg*B, C, H, W] (view-major).
        ref_feats: the same blocks on the perturbed view [Vg*B, ...] (source="perturb"); ignored for
        source="views". Returns (sample_w [Vg*B] | None, layer_w [Vg*B, L] | None, stats dict)."""
        L = len(teacher_feats)
        if self.source == "perturb":
            cons = torch.stack([consistency_from_maps(a, b) for a, b in zip(teacher_feats, ref_feats)], 1)  # [N, L]
        else:
            if n_views < 2:
                raise ValueError("consistency source 'views' needs >= 2 global views")
            per_view = [f.float().chunk(n_views) for f in teacher_feats]  # L x Vg x [B,..]
            B = per_view[0][0].shape[0]
            cons = torch.zeros(B, L, device=teacher_feats[0].device)
            pairs = 0
            for i in range(n_views):
                for j in range(i + 1, n_views):
                    cons = cons + torch.stack([consistency_from_pooled(per_view[l][i], per_view[l][j]) for l in range(L)], 1)
                    pairs += 1
            cons = (cons / pairs).repeat(n_views, 1)  # same weight for every view of the same image
        stats = {"weight/cons_mean": cons[:, -1].mean(), "weight/cons_min": cons[:, -1].min()}
        sample_w = layer_w = None
        if "sample" in self.levels:
            sample_w = self._shape(cons[:, -1])
            stats.update({"weight/sample_mean": sample_w.mean(), "weight/sample_min": sample_w.min(),
                          "weight/sample_max": sample_w.max(), "weight/sample_std": sample_w.std()})
        if "layer" in self.levels:
            layer_w = self._shape(cons)
            for l in range(L):
                stats[f"weight/layer{l}"] = layer_w[:, l].mean()
        return sample_w, layer_w, stats
