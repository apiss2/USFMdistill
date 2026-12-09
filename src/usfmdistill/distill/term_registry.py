"""Builds the list of loss terms from the (Hydra-style) loss config."""
from __future__ import annotations

import torch.nn as nn

from usfmdistill.distill.terms import DenseTerm, DSMIMFreqTerm, DSMIMSpatialTerm, GlobalTerm, RelationTerm
from usfmdistill.distill.terms_dino import DinoTerm, GramTerm, IBotTerm, KoLeoTerm

DEFAULT_PROTOTYPES = "checkpoints/prototypes_usfm.pt"
EXTRA_TERMS = ("ds_mim_spatial", "ds_mim_freq", "dino", "ibot", "koleo", "gram")


def build_terms(*, channels, global_weight, global_target, dense_weights, dense_kind, dense_cosine_weight,
                relation_weight, terms=None) -> nn.ModuleDict:
    """Baseline terms (global, dense, relation) plus every entry of ``terms`` with weight > 0."""
    out = nn.ModuleDict()
    if global_weight > 0:
        out["global"] = GlobalTerm(global_weight, global_target)
    out["dense"] = DenseTerm(dense_weights, dense_kind, dense_cosine_weight)
    if relation_weight > 0:
        out["relation"] = RelationTerm(relation_weight)
    protos = {}

    def load(path):
        if path not in protos:
            from usfmdistill.distill.prototypes import FixedPrototypes
            protos[path] = FixedPrototypes.load_pair(path)[:2]
        return protos[path]

    for name, cfg in (terms or {}).items():
        cfg = dict(cfg or {})
        if name not in EXTRA_TERMS:
            raise KeyError(f"unknown loss term '{name}' (known: {EXTRA_TERMS})")
        w = float(cfg.pop("weight", 1.0))
        if w <= 0:
            continue
        path = cfg.pop("prototypes_path", DEFAULT_PROTOTYPES)
        if name == "ds_mim_spatial":
            out[name] = DSMIMSpatialTerm(w, **cfg)
        elif name == "ds_mim_freq":
            out[name] = DSMIMFreqTerm(w, **cfg)
        elif name == "koleo":
            out[name] = KoLeoTerm(w)
        elif name == "gram":
            out[name] = GramTerm(w, **cfg)
        elif name == "dino":
            out[name] = DinoTerm(w, load(path)[0], channels[-1], **cfg)
        elif name == "ibot":
            stage = cfg.pop("stage", 2)
            out[name] = IBotTerm(w, load(path)[1], channels[stage], stage=stage, **cfg)
    return out
