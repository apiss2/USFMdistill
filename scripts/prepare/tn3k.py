"""TN3K -> data/downstream/tn3k/{train,val,test}/{images,masks}  (masks: PNG, {0,1})

train/val come from tn3k-trainval-fold<k>.json (default fold 0); test is the official test set.
uv run python scripts/prepare/tn3k.py [--src ...] [--dst ...] [--fold 0]
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

SRC = Path("data/raw/tn3k/tn3k/Thyroid Dataset/tn3k")


def convert_mask(src: Path, dst: Path):
    m = np.array(Image.open(src).convert("L"))
    # masks are JPEG-compressed (values near 0 / 255): binarize
    Image.fromarray((m > 127).astype(np.uint8)).save(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--dst", type=Path, default=Path("data/downstream/tn3k"))
    ap.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()
    fold = json.load(open(a.src / f"tn3k-trainval-fold{a.fold}.json"))
    splits = {
        "train": [("trainval", f"{i:04d}") for i in fold["train"]],
        "val": [("trainval", f"{i:04d}") for i in fold["val"]],
        "test": [("test", p.stem) for p in sorted((a.src / "test-image").glob("*.jpg"))],
    }
    for s, items in splits.items():
        (a.dst / s / "images").mkdir(parents=True, exist_ok=True)
        (a.dst / s / "masks").mkdir(parents=True, exist_ok=True)
        for base, stem in items:
            shutil.copy2(a.src / f"{base}-image" / f"{stem}.jpg", a.dst / s / "images" / f"{stem}.jpg")
            convert_mask(a.src / f"{base}-mask" / f"{stem}.jpg", a.dst / s / "masks" / f"{stem}.png")
    print("split sizes:", {s: len(v) for s, v in splits.items()})


if __name__ == "__main__":
    main()
