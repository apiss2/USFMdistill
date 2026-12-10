import pytest
import torch

from usfmdistill.models.backbones import build_backbone
from usfmdistill.models.teacher.vit_backbone import ViTFeatureBackbone


@pytest.mark.parametrize("kind,dim", [("usfm", 768), ("tinyusfm", 192)])
def test_vit_shapes_and_grad(kind, dim):
    m = ViTFeatureBackbone(kind)
    out = m(torch.randn(2, 3, 224, 224))
    assert [tuple(s.shape) for s in out["stages"]] == [
        (2, dim, 56, 56),
        (2, dim, 28, 28),
        (2, dim, 14, 14),
        (2, dim, 7, 7),
    ]
    assert out["pooled"].shape == (2, dim)
    assert m.channels == [dim] * 4 and m.strides == [4, 8, 16, 32] and m.num_features == dim
    sum(s.mean() for s in out["stages"]).backward()
    assert all(p.requires_grad for p in m.parameters())
    assert m.vit.blocks[0].attn.qkv.weight.grad is not None


def test_build_backbone_kinds():
    assert build_backbone({"kind": "usfm"}).channels == [768] * 4
    assert build_backbone({"kind": "tinyusfm", "drop_path": 0.0}).num_features == 192
    assert build_backbone({"kind": "student", "name": "resnet18", "init": "scratch"}).channels == [64, 128, 256, 512]
    with pytest.raises(ValueError):
        build_backbone({"kind": "nope"})


def test_distilled_roundtrip(tmp_path):
    a = build_backbone({"kind": "student", "name": "resnet18", "init": "scratch"})
    torch.save(a.model.state_dict(), tmp_path / "s.pt")
    b = build_backbone({"kind": "student", "name": "resnet18", "init": "distilled", "ckpt": str(tmp_path / "s.pt")})
    for (k, p), q in zip(a.model.state_dict().items(), b.model.state_dict().values(), strict=False):
        assert torch.equal(p, q), k


def test_distilled_export_format(tmp_path):
    a = build_backbone({"kind": "student", "name": "resnet18", "init": "scratch"})
    torch.save({"state_dict": a.model.state_dict(), "student": "resnet18"}, tmp_path / "s.pt")
    b = build_backbone({"kind": "student", "name": "resnet18", "init": "distilled", "ckpt": str(tmp_path / "s.pt")})
    assert torch.equal(a.model.conv1.weight, b.model.conv1.weight)
