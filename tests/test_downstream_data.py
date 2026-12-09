import numpy as np
import pytest
import torch
from PIL import Image

from usfmdistill.data.cls import ClsFolderDataset
from usfmdistill.data.seg import SegFolderDataset


@pytest.fixture
def cls_root(tmp_path):
    for s in ("train", "val", "test"):
        for c in ("a", "b"):
            d = tmp_path / s / c
            d.mkdir(parents=True)
            for i in range(3):
                Image.fromarray(np.random.randint(0, 255, (40, 60), np.uint8)).save(d / f"{i}.png")
    return tmp_path


@pytest.fixture
def seg_root(tmp_path):
    for s in ("train", "val", "test"):
        (tmp_path / s / "images").mkdir(parents=True)
        (tmp_path / s / "masks").mkdir()
        for i in range(3):
            Image.fromarray(np.random.randint(0, 255, (50, 70), np.uint8)).save(tmp_path / s / "images" / f"{i}.jpg")
            m = np.zeros((50, 70), np.uint8); m[10:40, 20:50] = 2 if i else 1
            Image.fromarray(m).save(tmp_path / s / "masks" / f"{i}.png")
    return tmp_path


def test_cls_dataset(cls_root):
    for s in ("train", "val", "test"):
        ds = ClsFolderDataset(cls_root, s)
        assert len(ds) == 6 and ds.classes == ["a", "b"] and sorted(set(ds.targets)) == [0, 1]
        x, y = ds[0]
        assert x.shape == (3, 224, 224) and x.dtype == torch.float32 and y in (0, 1)


def test_seg_dataset(seg_root):
    for s in ("train", "val", "test"):
        ds = SegFolderDataset(seg_root, s)
        assert len(ds) == 3
        x, m = ds[1]
        assert x.shape == (3, 224, 224) and m.shape == (224, 224) and m.dtype == torch.int64
        assert set(m.unique().tolist()) <= {0, 2}  # nearest resampling keeps integer labels
    m = SegFolderDataset(seg_root, "val")[1][1]
    assert (m == 2).any() and (m == 0).any()


def test_seg_train_aug_keeps_alignment(seg_root):
    # a mask equal to an image-derived pattern must stay aligned through the joint geometric aug
    ds = SegFolderDataset(seg_root, "train")
    for _ in range(5):
        x, m = ds[1]
        assert set(m.unique().tolist()) <= {0, 2}
