import pytest
import torch.nn as nn

from usfmdistill.finetune.param_groups import build_param_groups, layer_ids
from usfmdistill.models.backbones import build_backbone

CNNS = ["resnet18", "convnext_tiny", "mobilenetv3_small", "efficientnet_b0", "regnety_016", "mobilenetv4_small"]


@pytest.mark.parametrize("name", CNNS)
def test_cnn_layer_ids(name):
    bb = build_backbone({"kind": "student", "name": name, "init": "scratch"})
    ids, top = layer_ids(bb)
    assert top == 4 and set(ids.values()) == {0, 1, 2, 3, 4}, set(ids.values())
    assert len(ids) == len(list(bb.named_parameters()))
    # ids are monotone in module order
    seq = [ids[n] for n, _ in bb.named_parameters()]
    assert seq == sorted(seq)


def test_cnn_lr_decay():
    bb = build_backbone({"kind": "student", "name": "resnet18", "init": "scratch"})
    head = nn.Linear(512, 3)
    gs = build_param_groups(bb, [head], lr=1e-3, weight_decay=0.05, layer_decay=0.5)
    scales = {g["name"]: g["lr_scale"] for g in gs}
    assert scales["bb/0/False"] == pytest.approx(0.5**4)
    assert scales["bb/4/False"] == pytest.approx(1.0)
    assert scales["head/False"] == 1.0
    for g in gs:
        assert g["lr"] == pytest.approx(1e-3 * g["lr_scale"])
        assert (g["weight_decay"] == 0.0) == g["name"].endswith("True")
    assert sum(len(g["params"]) for g in gs) == len(list(bb.parameters())) + 2


def test_vit_lr_decay():
    bb = build_backbone({"kind": "tinyusfm", "drop_path": 0.0})
    ids, top = layer_ids(bb)
    assert top == 13
    assert ids["vit.patch_embed.proj.weight"] == 0 and ids["vit.cls_token"] == 0
    assert ids["vit.blocks.0.attn.qkv.weight"] == 1 and ids["vit.blocks.11.mlp.fc2.weight"] == 12
    assert ids["vit.norm.weight"] == 13 and ids["fpn2.weight"] == 13
    gs = build_param_groups(bb, [], 1.0, 0.05, 0.9)
    s = {g["name"]: g["lr_scale"] for g in gs}
    assert s["bb/12/False"] == pytest.approx(0.9) and s["bb/0/False"] == pytest.approx(0.9**13)
    assert s["bb/13/False"] == 1.0
    # pos_embed / cls_token are no-decay
    nd = [g for g in gs if g["name"] == "bb/0/True"][0]
    assert any(p is bb.vit.pos_embed for p in nd["params"])
