"""Classification folders (TinyUSFM-compatible): root/{train,val,test}/<class>/*.png."""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .transforms import IMAGENET_MEAN, IMAGENET_STD

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
BICUBIC = T.InterpolationMode.BICUBIC


def cls_transform(train: bool, size: int = 224):
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([T.Resize((size, size), interpolation=BICUBIC, antialias=True)] + norm)
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25), interpolation=BICUBIC, antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10, interpolation=T.InterpolationMode.BILINEAR),
        T.ColorJitter(brightness=0.2, contrast=0.2),
    ] + norm)


class ClsFolderDataset(Dataset):
    def __init__(self, root, split: str, train: bool | None = None, size: int = 224, classes: list[str] | None = None):
        root = Path(root)
        self.classes = classes or sorted(p.name for p in (root / "train").iterdir() if p.is_dir())
        self.samples = [(f, i) for i, c in enumerate(self.classes)
                        for f in sorted((root / split / c).glob("*")) if f.suffix.lower() in IMG_EXT]
        if not self.samples:
            raise FileNotFoundError(f"no images under {root / split}")
        self.tf = cls_transform(split == "train" if train is None else train, size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        f, y = self.samples[i]
        img = Image.open(f).convert("L").convert("RGB")
        return self.tf(img), y

    @property
    def targets(self):
        return [y for _, y in self.samples]


def _worker_init(_):
    torch.set_num_threads(1)  # avoid CPU oversubscription with many workers


def make_loader(ds, batch_size, num_workers=4, shuffle=False, drop_last=False):
    return DataLoader(ds, batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=drop_last,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0,
                      worker_init_fn=_worker_init)
