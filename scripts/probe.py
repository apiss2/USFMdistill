"""Frozen-feature linear probe on Fetal Planes DB: teacher vs student-init vs distilled student.

uv run python scripts/probe.py --student resnet18 --pretrained 0 --student-ckpt out/student.pt
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from usfmdistill.data.transforms import eval_transform
from usfmdistill.models.student import build_student
from usfmdistill.models.teacher.usfm import build_usfm_teacher

ROOT = Path("data/raw/fetal_planes/FETAL_PLANES_ZENODO")


class Planes(Dataset):
    def __init__(self, rows):
        self.rows, self.tf = rows, eval_transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        n, y = self.rows[i]
        return self.tf(Image.open(ROOT / "Images" / f"{n}.png").convert("L").convert("RGB")), y


def load_rows(max_train=None, seed=0):
    tr, te, classes = [], [], {}
    with open(ROOT / "FETAL_PLANES_DB_data.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter=";"):
            r = {k.strip(): v.strip() for k, v in r.items()}
            y = classes.setdefault(r["Plane"], len(classes))
            (tr if r["Train"] == "1" else te).append((r["Image_name"], y))
    if max_train and len(tr) > max_train:
        idx = np.random.RandomState(seed).permutation(len(tr))[:max_train]
        tr = [tr[i] for i in idx]
    return tr, te, classes


@torch.no_grad()
def extract(fn, rows, dev, bs=128, nw=6):
    dl = DataLoader(Planes(rows), batch_size=bs, num_workers=nw)
    X, Y = [], []
    for x, y in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            X.append(fn(x.to(dev)).float().cpu())
        Y.append(y)
    return torch.cat(X).numpy(), torch.cat(Y).numpy()


def probe(name, fn, tr, te, dev):
    Xtr, ytr = extract(fn, tr, dev)
    Xte, yte = extract(fn, te, dev)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=0.5).fit(sc.transform(Xtr), ytr)
    p = clf.predict(sc.transform(Xte))
    acc, f1 = accuracy_score(yte, p), f1_score(yte, p, average="macro")
    print(f"RESULT {name:28s} dim={Xtr.shape[1]:5d} acc={acc:.4f} macroF1={f1:.4f}", flush=True)
    return acc, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="resnet18")
    ap.add_argument("--pretrained", type=int, default=0)
    ap.add_argument("--student-ckpt", default=None, help="exported backbone state dict (scripts/export_student.py)")
    ap.add_argument("--teacher-ckpt", default="checkpoints/usfm_vitb.pth")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--skip-teacher", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    tr, te, classes = load_rows(a.max_train)
    if a.max_test:
        te = te[:: max(1, len(te) // a.max_test)]
    print(f"train={len(tr)} test={len(te)} classes={classes}")

    if not a.skip_teacher:
      teacher, _ = build_usfm_teacher(a.teacher_ckpt)
      teacher.to(dev)
      probe("teacher USFM (pooled)", lambda x: teacher.forward_intermediates(x, layers=(11,))["pooled"], tr, te, dev)
      probe("teacher USFM (mean patch)", lambda x: teacher.forward_intermediates(x, layers=(11,), norm=True)["feats"][0].mean((2, 3)), tr, te, dev)
      del teacher

    st = build_student(a.student, pretrained=bool(a.pretrained)).to(dev).eval()
    probe(f"student init ({a.student})", lambda x: st(x)["pooled"], tr, te, dev)
    if a.student_ckpt:
        ck = torch.load(a.student_ckpt, map_location="cpu", weights_only=True)
        print(st.model.load_state_dict(ck["state_dict"]))
        probe(f"student distilled ({a.student})", lambda x: st(x)["pooled"], tr, te, dev)


if __name__ == "__main__":
    main()
