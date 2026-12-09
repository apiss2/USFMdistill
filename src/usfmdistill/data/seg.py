"""Segmentation folders (TinyUSFM-compatible): root/{train,val,test}/{images,masks}/<stem>.<ext>
with integer label masks (0 = background)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2 as T

from .cls import IMG_EXT
from .transforms import IMAGENET_MEAN, IMAGENET_STD


def seg_transform(train: bool, size: int = 224):
    """Joint image+mask transform (tv_tensors.Mask is resampled with nearest, photometric ops skip it)."""
    tail = [T.ToDtype(torch.float32, scale=True)]
    if not train:
        geo = [T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC, antialias=True)]
        return T.Compose(geo + tail)
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.2, contrast=0.2),
    ] + tail)


class SegFolderDataset(Dataset):
    def __init__(self, root, split: str, train: bool | None = None, size: int = 224):
        d = Path(root) / split
        masks = {p.stem: p for p in (d / "masks").iterdir() if p.suffix.lower() in IMG_EXT}
        self.pairs = [(p, masks[p.stem]) for p in sorted((d / "images").iterdir())
                      if p.suffix.lower() in IMG_EXT and p.stem in masks]
        if not self.pairs:
            raise FileNotFoundError(f"no image/mask pairs under {d}")
        self.tf = seg_transform(split == "train" if train is None else train, size)
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        img = Image.open(ip).convert("L").convert("RGB")
        mask = np.array(Image.open(mp))
        if mask.ndim == 3:
            mask = mask[..., 0]
        img, mask = self.tf(tv_tensors.Image(img), tv_tensors.Mask(torch.from_numpy(mask.astype(np.int64))))
        img = (torch.as_tensor(img) - self.mean) / self.std
        return img, torch.as_tensor(mask).long().reshape(mask.shape[-2:])
