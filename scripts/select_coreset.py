"""Feature-gradient coreset selection over the distillation pool.

uv run python scripts/select_coreset.py --ratio 0.1 [--limit N] [--n_aug 3] [--student resnet18]

Applies the same exclusions as the distillation dataset (orig_split == test, non-empty
benchmark_overlap) and writes data/pretrain/manifest_coreset_<N>.csv (same columns as the manifest),
usable with `data.manifest=manifest_coreset_<N>.csv`.

Per-sample "gradient" = norm of d(baseline global-cosine loss)/d(last Linear of the student's global
projector) for a freshly initialised (seeded) student + projector. The loss is L = 1 - cos(g, t) with
g = W h + b, so the gradient of W is outer(dL/dg, h) and its Frobenius norm is ||dL/dg|| * ||h|| (the
bias gradient adds ||dL/dg||^2); this is computed exactly, per sample, from one backward pass. It is
measured under --n_aug random augmentations per image; their mean/std give the stability and
magnitude scores (TinyUSFM uses the spread over early training epochs instead).
"""
import argparse
import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from usfmdistill.data.coreset import gradient_quality, select_coreset
from usfmdistill.data.transforms import eval_transform, train_transform
from usfmdistill.data.unlabeled import UnlabeledManifestDataset
from usfmdistill.models.adapters import StagewiseProjectors
from usfmdistill.models.student import build_student
from usfmdistill.models.teacher.usfm import build_usfm_teacher
from usfmdistill.utils.seed import seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/pretrain")
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--ratio", type=float, default=0.1)
    ap.add_argument("--size", type=int, default=None, help="target coreset size (overrides --ratio)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n_aug", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.5, help="stability vs magnitude")
    ap.add_argument("--beta", type=float, default=0.5, help="quality vs centroid-distance rank")
    ap.add_argument("--cluster_size", type=int, default=50)
    ap.add_argument("--student", default="resnet18")
    ap.add_argument("--teacher_ckpt", default="checkpoints/usfm_vitb.pth")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seed_everything(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = UnlabeledManifestDataset(a.root, a.manifest, limit=a.limit)
    N = len(ds)
    print(f"[coreset] {N} candidate images")
    teacher, _ = build_usfm_teacher(a.teacher_ckpt, arch="pretrain")
    teacher = teacher.to(dev).eval()
    student = build_student(a.student, pretrained=False).to(dev).train()
    proj = StagewiseProjectors(student.channels).to(dev).train()
    last = proj.glob.net[-1]

    def run(transform):
        ds.transform = transform
        return DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, pin_memory=True)

    t0 = time.time()
    feats = []
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        for x in run(eval_transform()):
            feats.append(teacher.forward_intermediates(x.to(dev), layers=(11,))["mean_patch"].float().cpu())
    feats = torch.cat(feats)
    print(f"[coreset] teacher features {tuple(feats.shape)} in {time.time() - t0:.0f}s")

    gn = torch.zeros(N, a.n_aug)
    for aug in range(a.n_aug):
        i = 0
        for x in run(train_transform()):
            x = x.to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                with torch.no_grad():
                    tgt = teacher.forward_intermediates(x, layers=(11,))["mean_patch"].float()
                    pooled = student(x)["pooled"]
                h = proj.glob.net[1](proj.glob.net[0](pooled.float())).float().detach()
            g = last(h)
            loss = (1 - torch.nn.functional.cosine_similarity(g, tgt, dim=-1)).sum()
            (dg,) = torch.autograd.grad(loss, g)
            # ||dW||_F^2 = ||dg||^2 ||h||^2 ; bias grad adds ||dg||^2
            n = dg.norm(dim=-1) * torch.sqrt(h.norm(dim=-1) ** 2 + 1)
            gn[i:i + len(x), aug] = n.cpu()
            i += len(x)
        print(f"[coreset] gradient pass {aug + 1}/{a.n_aug}")
    quality = gradient_quality(gn, a.alpha)
    ratio = a.size / N if a.size else a.ratio
    idx = select_coreset(feats, ds.sources, quality, ratio, a.cluster_size, a.beta, a.seed)
    out = Path(a.out) if a.out else Path(a.root) / f"manifest_coreset_{len(idx)}.csv"
    with open(Path(a.root) / a.manifest, newline="", encoding="utf-8") as f:
        fields = csv.DictReader(f).fieldnames
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(ds.rows[i] for i in idx)
    per_src = {}
    for i in idx:
        per_src[ds.sources[i]] = per_src.get(ds.sources[i], 0) + 1
    print(f"[coreset] kept {len(idx)}/{N} ({len(idx) / N:.1%}) -> {out}\n[coreset] per source: {per_src}")


if __name__ == "__main__":
    main()
