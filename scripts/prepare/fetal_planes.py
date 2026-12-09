"""Fetal Planes DB -> data/downstream/fetal_planes/{train,val,test}/<Plane>/*.png

Val = ~10% of the official train split, split by Patient_num (no patient appears in two splits).
uv run python scripts/prepare/fetal_planes.py [--src ...] [--dst ...] [--val-frac 0.1] [--seed 0]
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

SRC = Path("data/raw/fetal_planes/FETAL_PLANES_ZENODO")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--dst", type=Path, default=Path("data/downstream/fetal_planes"))
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = []
    with open(a.src / "FETAL_PLANES_DB_data.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter=";"):
            r = {k.strip(): v.strip() for k, v in r.items()}
            rows.append((r["Image_name"], r["Plane"].replace(" ", "_"), r["Patient_num"], r["Train"] == "1"))
    train = [r for r in rows if r[3]]
    by_patient = defaultdict(list)
    for r in train:
        by_patient[r[2]].append(r)
    patients = sorted(by_patient)
    random.Random(a.seed).shuffle(patients)
    n_val, val_p = int(round(a.val_frac * len(train))), set()
    cnt = 0
    for p in patients:
        if cnt >= n_val:
            break
        val_p.add(p)
        cnt += len(by_patient[p])
    split_of = {}
    for r in rows:
        split_of[r[0]] = "test" if not r[3] else ("val" if r[2] in val_p else "train")
    sizes = defaultdict(int)
    for name, cls, _, _ in rows:
        s = split_of[name]
        out = a.dst / s / cls
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(a.src / "Images" / f"{name}.png", out / f"{name}.png")
        sizes[s] += 1
    tr_p = {r[2] for r in train} - val_p
    assert not (tr_p & val_p)
    print("split sizes:", dict(sizes), "| val patients:", len(val_p), "train patients:", len(tr_p))


if __name__ == "__main__":
    main()
