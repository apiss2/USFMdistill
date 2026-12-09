"""One entry point for every fine-tunable backbone: distilled/pretrained/scratch CNN, USFM, TinyUSFM."""
from __future__ import annotations

import logging

import torch
import torch.nn as nn

from .student import build_student
from .teacher.vit_backbone import ViTFeatureBackbone

logger = logging.getLogger(__name__)


def build_backbone(cfg) -> nn.Module:
    """cfg (dict/DictConfig): kind in {student, usfm, tinyusfm}.

    student: name (alias or timm name), init in {scratch, pretrained, distilled}, ckpt (distilled only).
    usfm/tinyusfm: ckpt (path or None => random init), drop_path.
    """
    kind = cfg["kind"]
    if kind == "student":
        init = cfg.get("init", "scratch")
        if init not in ("scratch", "pretrained", "distilled"):
            raise ValueError(f"unknown init {init!r}")
        bb = build_student(cfg["name"], pretrained=(init == "pretrained"))
        if init == "distilled":
            sd = torch.load(cfg["ckpt"], map_location="cpu", weights_only=True)
            if "state_dict" in sd:  # scripts/export_student.py format: {"state_dict", "student"}
                sd = sd["state_dict"]
            info = bb.model.load_state_dict(sd, strict=False)
            logger.warning("distilled load: missing=%s unexpected=%s", info.missing_keys, info.unexpected_keys)
            if info.missing_keys or info.unexpected_keys:
                raise RuntimeError(f"distilled checkpoint mismatch: {info}")
        return bb
    if kind in ("usfm", "tinyusfm"):
        return ViTFeatureBackbone(kind, ckpt=cfg.get("ckpt"), drop_path=cfg.get("drop_path", 0.1))
    raise ValueError(f"unknown backbone kind {kind!r}")
