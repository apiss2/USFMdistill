import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .transforms import train_transform


class UnlabeledManifestDataset(Dataset):
    """Manifest-based unlabeled image dataset (grayscale -> 3ch). Returns a normalized tensor."""

    def __init__(self, root="data/pretrain", manifest="manifest.csv", exclude_splits=("test",),
                 exclude_sources=(), transform=None, limit=None, exclude_benchmark_overlap=True):
        self.root = Path(root)
        self.transform = transform or train_transform()
        exclude_splits, exclude_sources = set(exclude_splits or ()), set(exclude_sources or ())
        self.paths, self.sources, self.rows = [], [], []
        self.kept_by_split = {}
        with open(self.root / manifest, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("orig_split") in exclude_splits or r["source"] in exclude_sources:
                    continue
                if exclude_benchmark_overlap and (r.get("benchmark_overlap") or "").strip():
                    continue
                self.kept_by_split[r.get("orig_split", "")] = self.kept_by_split.get(r.get("orig_split", ""), 0) + 1
                self.paths.append(r["path"])
                self.sources.append(r["source"])
                self.rows.append(r)
        if limit:
            self.paths, self.sources, self.rows = self.paths[:limit], self.sources[:limit], self.rows[:limit]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.root / self.paths[i]).convert("L").convert("RGB")
        return self.transform(img)


def make_loader(ds, batch_size=64, num_workers=6, shuffle=True, collate_fn=None):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      persistent_workers=num_workers > 0, pin_memory=True, drop_last=shuffle, collate_fn=collate_fn)
