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
