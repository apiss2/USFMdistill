from __future__ import annotations

import math
import random

import numpy as np
import torch


class BlockMaskGenerator:
    def __init__(
        self,
        grid=(14, 14),
        ratio=(0.1, 0.5),
        prob=1.0,
        min_block=4,
        min_aspect=0.3,
        max_attempts=10,
        rng: random.Random | None = None,
    ):
        self.h, self.w = grid
        self.ratio = (float(ratio[0]), float(ratio[1]))
        if not 0.0 <= self.ratio[0] <= self.ratio[1] <= 1.0:
            raise ValueError(f"bad ratio range {ratio}")
        self.prob = float(prob)
        self.min_block = min_block
        self.log_aspect = (math.log(min_aspect), math.log(1 / min_aspect))
        self.max_attempts = max_attempts
        self._rng = rng

    @property
    def rng(self):
        return self._rng if self._rng is not None else random

    def _block(self, mask: np.ndarray, budget: int) -> int:
        for _ in range(self.max_attempts):
            area = self.rng.uniform(self.min_block, max(self.min_block, budget))
            aspect = math.exp(self.rng.uniform(*self.log_aspect))
            bh, bw = int(round(math.sqrt(area * aspect))), int(round(math.sqrt(area / aspect)))
            if 0 < bh <= self.h and 0 < bw <= self.w:
                top, left = self.rng.randint(0, self.h - bh), self.rng.randint(0, self.w - bw)
                region = mask[top : top + bh, left : left + bw]
                new = bh * bw - int(region.sum())
                if 0 < new <= budget:
                    region[:] = True
                    return new
        return 0

    def sample(self, ratio: float | None = None) -> torch.Tensor:
        if ratio is None:
            if self.rng.random() >= self.prob:
                return torch.zeros(self.h, self.w, dtype=torch.bool)
            ratio = self.rng.uniform(*self.ratio)
        target = int(self.h * self.w * ratio)
        mask = np.zeros((self.h, self.w), dtype=bool)
        count = 0
        while count < target:
            added = self._block(mask, target - count)
            if added == 0:
                break
            count += added
        if count < target:
            free = np.flatnonzero(~mask.reshape(-1))
            pick = self.rng.sample(list(free), target - count)
            mask.reshape(-1)[pick] = True
        return torch.from_numpy(mask)

    def __call__(self, n_views: int = 1) -> torch.Tensor:
        return torch.stack([self.sample() for _ in range(n_views)])
