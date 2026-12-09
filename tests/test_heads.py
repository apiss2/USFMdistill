import pytest
import torch

from usfmdistill.models.backbones import build_backbone
from usfmdistill.models.heads import ClsHead, build_seg_decoder

BBS = [
    {"kind": "student", "name": "mobilenetv3_small", "init": "scratch"},
    {"kind": "student", "name": "resnet18", "init": "scratch"},
    {"kind": "tinyusfm", "drop_path": 0.0},
]


@pytest.mark.parametrize("cfg", BBS)
@pytest.mark.parametrize("dec", ["upernet", "fpn"])
def test_seg_decoders(cfg, dec):
    bb = build_backbone(cfg).eval()
    head = build_seg_decoder(dec, bb.channels, 3, channels=32)
    x = torch.randn(2, 3, 224, 224)
    y = head(bb(x)["stages"], x.shape[-2:])
    assert y.shape == (2, 3, 224, 224)
    y.mean().backward()


@pytest.mark.parametrize("cfg", BBS)
@pytest.mark.parametrize("hidden", [0, 64])
def test_cls_head(cfg, hidden):
    bb = build_backbone(cfg).eval()
    h = ClsHead(bb.num_features, 5, hidden=hidden)
    assert h(bb(torch.randn(2, 3, 224, 224))).shape == (2, 5)
