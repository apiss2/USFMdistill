import csv

import pytest
import torch
from PIL import Image

from usfmdistill.data.unlabeled import UnlabeledManifestDataset
from usfmdistill.distill.module import DistillModule


def test_dataset_filters(tmp_path):
    (tmp_path / "images").mkdir()
    rows = []
    for i, (src, sp) in enumerate([("a", "train"), ("a", "test"), ("b", "")]):
        Image.new("L", (300, 260), 100).save(tmp_path / "images" / f"{i}.png")
        rows.append(dict(path=f"images/{i}.png", source=src, orig_path="", orig_split=sp, width=300, height=260))
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    ds = UnlabeledManifestDataset(tmp_path)
    assert len(ds) == 2 and ds[0].shape == (3, 224, 224)
    assert len(UnlabeledManifestDataset(tmp_path, exclude_sources=["b"])) == 1


def test_module_step_and_no_teacher_in_state():
    m = DistillModule("resnet18", teacher_ckpt=None, relation_weight=1.0, max_steps=10, warmup_steps=2)
    assert not any(k.startswith("teacher.") for k in m.state_dict())
    assert all(not p.requires_grad for p in m.teacher.parameters())
    m.train()
    assert not m.teacher.training
    m.log = lambda *a, **k: None
    m.log_dict = lambda *a, **k: None
    loss = m.training_step(torch.randn(2, 3, 224, 224), 0)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in m.teacher.parameters())
    assert any(p.grad is not None for p in m.student.parameters())


def test_benchmark_overlap_filter(tmp_path):
    (tmp_path / "images").mkdir()
    Image.new("L", (64, 64), 5).save(tmp_path / "images" / "x.png")
    lines = [
        "path,source,orig_path,orig_split,width,height,benchmark_overlap",
        "images/x.png,a,,train,64,64,",
        "images/x.png,a,,train,64,64,UF1990",
    ]
    (tmp_path / "manifest.csv").write_text(chr(10).join(lines) + chr(10))
    assert len(UnlabeledManifestDataset(tmp_path)) == 1
    assert len(UnlabeledManifestDataset(tmp_path, exclude_benchmark_overlap=False)) == 2


def _bare(**kw):
    m = DistillModule("resnet18", teacher_ckpt=None, **kw)
    m.log = lambda *a, **k: None
    m.log_dict = lambda *a, **k: None
    return m


def test_defaults_depend_on_pretrained():
    a = _bare(pretrained=False)
    assert a.hparams.backbone_lr_mult == 1.0 and a.hparams.freeze_backbone_steps == 0
    assert a.hparams.global_target == "mean_patch"


def test_freeze_then_unfreeze():
    m = _bare(freeze_backbone_steps=3, max_steps=10, warmup_steps=2)
    m.train()
    m.update_freeze(0)
    assert not any(p.requires_grad for p in m.student.parameters())
    assert not m.student.training  # BN stays in eval
    m.train()  # Lightning re-calls train() each epoch
    assert not m.student.training
    bn = next(x for x in m.student.modules() if isinstance(x, torch.nn.BatchNorm2d))
    before = bn.running_mean.clone()
    loss = m.training_step(torch.randn(2, 3, 224, 224), 0)
    loss.backward()
    assert torch.equal(bn.running_mean, before)
    assert all(p.grad is None for p in m.student.parameters())
    assert all(p.grad is not None for p in m.projectors.parameters())
    m.update_freeze(2)
    assert not m.student.training
    m.update_freeze(3)
    assert all(p.requires_grad for p in m.student.parameters()) and m.student.training


def test_param_group_lrs_and_schedule():
    m = _bare(lr=1e-3, backbone_lr_mult=0.1, freeze_backbone_steps=5, warmup_steps=4, max_steps=100)
    out = m.configure_optimizers()
    opt, sch = out["optimizer"], out["lr_scheduler"]["scheduler"]
    lrs = {g["name"]: g["lr"] for g in opt.param_groups}
    # LambdaLR sets initial lr = base * lambda(0): backbone is 0 while frozen
    assert lrs["backbone_decay"] == 0.0
    assert abs(lrs["proj_decay"] - 1e-3 / 4) < 1e-9
    for _ in range(5 + 3):
        opt.step(); sch.step()
    g = {x["name"]: x["lr"] for x in opt.param_groups}
    assert 0 < g["backbone_decay"] <= 1e-4 + 1e-12  # = base_lr * mult, never above it
    assert g["backbone_decay"] < g["proj_decay"]


def test_global_target_shapes():
    for tgt in ("cls", "mean_patch"):
        m = _bare(global_target=tgt)
        out = m.teacher.forward_intermediates(torch.randn(2, 3, 224, 224))
        assert out["cls"].shape == out["mean_patch"].shape == (2, 768)
        assert not torch.allclose(out["cls"], out["mean_patch"])
        assert torch.isfinite(m.training_step(torch.randn(2, 3, 224, 224), 0))
