from __future__ import annotations

import torch.nn as nn

from ..models.teacher.vit_backbone import ViTFeatureBackbone

NO_DECAY_KEYS = ("cls_token", "pos_embed", "relative_position_bias_table", "gamma_", "mask_token")


def _no_decay(name: str, p) -> bool:
    return p.ndim <= 1 or name.endswith(".bias") or any(k in name for k in NO_DECAY_KEYS)


def _vit_ids(bb: ViTFeatureBackbone) -> tuple[dict[str, int], int]:
    top = bb.num_blocks + 1
    ids = {}
    for n, _ in bb.named_parameters():
        if n.startswith("vit.blocks."):
            ids[n] = int(n.split(".")[2]) + 1
        elif n.startswith(("vit.norm.", "fpn")):
            ids[n] = top
        else:
            ids[n] = 0
    return ids, top


def _cnn_ids(bb) -> tuple[dict[str, int], int]:
    mods = list(bb.model.feature_info.module_name())
    flat = [m.replace(".", "_") for m in mods]

    def match(name: str):
        for j, (m, f) in enumerate(zip(mods, flat, strict=False)):
            if name.startswith((m + ".", f + ".")):
                return j
        return None

    ids: dict[str, int] = {}
    pending: list[str] = []
    seen_first = False
    for n, _ in bb.model.named_parameters():
        j = match(n)
        if j is None:
            pending.append(n)
            continue
        for q in pending:
            ids[q] = j + 1 if seen_first else 0
        pending = []
        seen_first = True
        ids[n] = j + 1
    for q in pending:
        ids[q] = len(mods)
    return {f"model.{k}": v for k, v in ids.items()}, len(mods)


def layer_ids(backbone: nn.Module) -> tuple[dict[str, int], int]:
    return _vit_ids(backbone) if isinstance(backbone, ViTFeatureBackbone) else _cnn_ids(backbone)


def build_param_groups(
    backbone: nn.Module, heads: list[nn.Module], lr: float, weight_decay: float, layer_decay: float
) -> list[dict]:
    ids, top = layer_ids(backbone)
    groups: dict[tuple, dict] = {}

    def add(key, name, p, lr_scale, wd):
        g = groups.setdefault(
            key,
            {
                "params": [],
                "lr_scale": lr_scale,
                "lr": lr * lr_scale,
                "weight_decay": wd,
                "name": "/".join(map(str, key)),
            },
        )
        g["params"].append(p)

    for n, p in backbone.named_parameters():
        if not p.requires_grad:
            continue
        i = ids[n]
        nd = _no_decay(n, p)
        add(("bb", i, nd), n, p, layer_decay ** (top - i), 0.0 if nd else weight_decay)
    for h in heads:
        for n, p in h.named_parameters():
            nd = _no_decay(n, p)
            add(("head", nd), n, p, 1.0, 0.0 if nd else weight_decay)
    return list(groups.values())
