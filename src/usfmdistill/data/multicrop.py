from __future__ import annotations

import torch
from torchvision import transforms as T

from .masking import BlockMaskGenerator
from .transforms import IMAGENET_MEAN, IMAGENET_STD


def _view(size, scale, jitter, blur_p, flip=True):
    ops = [T.RandomResizedCrop(size, scale=scale, interpolation=T.InterpolationMode.BICUBIC, antialias=True)]
    if flip:
        ops.append(T.RandomHorizontalFlip())
    ops += [
        T.ColorJitter(brightness=jitter, contrast=jitter),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.0))], p=blur_p),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return T.Compose(ops)


class MultiCropTransform:
    def __init__(
        self,
        n_global=2,
        n_local=0,
        global_size=224,
        local_size=96,
        global_scale=(0.32, 1.0),
        local_scale=(0.05, 0.32),
        jitter=0.2,
        global_blur_p=0.3,
        local_blur_p=0.5,
    ):
        self.n_global, self.n_local = n_global, n_local
        self.g = _view(global_size, tuple(global_scale), jitter, global_blur_p)
        self.l = _view(local_size, tuple(local_scale), jitter, local_blur_p)

    def __call__(self, img):
        out = {"global": torch.stack([self.g(img) for _ in range(self.n_global)])}
        if self.n_local:
            out["local"] = torch.stack([self.l(img) for _ in range(self.n_local)])
        return out


class DistillCollate:
    def __init__(self, mask_generator: BlockMaskGenerator | None = None):
        self.mask_generator = mask_generator

    def __call__(self, items):
        if torch.is_tensor(items[0]):
            batch = {"global": torch.stack(items).unsqueeze(1)}
        else:
            batch = {k: torch.stack([it[k] for it in items]) for k in items[0]}
        if self.mask_generator is not None:
            vg = batch["global"].shape[1]
            batch["mask"] = torch.stack([self.mask_generator(vg) for _ in items])
        return batch
