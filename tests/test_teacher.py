import importlib.util
from pathlib import Path

import pytest
import torch

from usfmdistill.models.teacher.usfm import build_usfm_teacher

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "usfm_vitb.pth"
VENDOR = ROOT / "vendor" / "TinyUSFM" / "model" / "usfm.py"


def test_pooled_matches_forward_features():
    torch.manual_seed(0)
    m, _ = build_usfm_teacher(None)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = m.forward_intermediates(x)
        ref = m.forward_features(x)
    assert len(out["feats"]) == 4
    for f in out["feats"]:
        assert f.shape == (2, 768, 14, 14)
    assert out["cls"].shape == (2, 768)
    assert torch.equal(out["pooled"], ref)


@pytest.mark.skipif(not VENDOR.exists(), reason="vendor TinyUSFM missing")
def test_matches_vendor():
    from functools import partial

    import torch.nn as nn

    spec = importlib.util.spec_from_file_location("vendor_usfm", VENDOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    ours, _ = build_usfm_teacher(None, arch="tinyusfm")
    # vendor defaults to qk_scale=True (scale 1.0); mirror that for a like-for-like check.
    ours = type(ours)(norm_layer=partial(nn.LayerNorm, eps=1e-6), qk_scale=True).eval()
    ref = mod.VisionTransformer(norm_layer=partial(nn.LayerNorm, eps=1e-6))
    ref.load_state_dict(ours.state_dict())
    ref.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        a = ours.forward_intermediates(x)["pooled"]
        b = ref.forward_features(x)
    torch.testing.assert_close(a, b, rtol=0, atol=1e-6)


@pytest.mark.skipif(not CKPT.exists(), reason="checkpoints/usfm_vitb.pth missing")
def test_ckpt_keys():
    m, info = build_usfm_teacher(CKPT)
    print("missing:", info.missing_keys)
    print("unexpected:", info.unexpected_keys)
    assert all(k.startswith("head.") for k in info.missing_keys), info.missing_keys
    assert set(info.unexpected_keys) <= {"mask_token"}, info.unexpected_keys
    out = m.forward_intermediates(torch.randn(1, 3, 224, 224))
    assert all(torch.isfinite(f).all() for f in out["feats"])

    # The TinyUSFM-style config does not match this checkpoint (documented in usfm.py).
    _, info2 = build_usfm_teacher(CKPT, arch="tinyusfm")
    print("tinyusfm-arch missing:", len(info2.missing_keys), "unexpected:", len(info2.unexpected_keys))
    assert not any(p.requires_grad for p in m.parameters())
    assert not m.training
