"""Build fixed DINO/iBOT prototypes by spherical k-means on frozen USFM features.

Usage: uv run python scripts/build_prototypes.py [--limit N] [--k-img 4096] [--k-patch 8192] [--out PATH]
"""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from usfmdistill.distill.prototypes import final_normed_tokens
from usfmdistill.models.teacher.usfm import build_usfm_teacher

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class PoolDataset(Dataset):
    def __init__(self, root: Path, paths, size=224):
        self.root, self.paths, self.size = root, list(paths), size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.root / self.paths[i]).convert("L").convert("RGB")
        w, h = im.size
        s = self.size / min(w, h)
        im = im.resize((max(self.size, round(w * s)), max(self.size, round(h * s))), Image.BICUBIC)
        w, h = im.size
        l, t = (w - self.size) // 2, (h - self.size) // 2
        im = im.crop((l, t, l + self.size, t + self.size))
        x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0
        return (x - MEAN) / STD


@torch.no_grad()
def spherical_kmeans(X, K, iters=10, chunk=32768, seed=0):
    """X [N, D] (unit-norm, fp16/32, on GPU). Returns (centroids [K, D] fp32 unit-norm, sizes [K], n_empty).

    Empty clusters are re-seeded with the points farthest (lowest cosine) from their current centroid.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    N, D = X.shape
    K = min(K, N)
    C = X[torch.randperm(N, generator=g)[:K].to(X.device)].float()

    def assign(C):
        Ch = C.to(X.dtype)
        idx = torch.empty(N, dtype=torch.long, device=X.device)
        sim = torch.empty(N, device=X.device)
        for i in range(0, N, chunk):
            s, a = (X[i:i + chunk] @ Ch.t()).float().max(1)
            idx[i:i + chunk], sim[i:i + chunk] = a, s
        return idx, sim

    def reseed(C, a, sim):
        cnt = torch.bincount(a, minlength=K)
        empty = (cnt == 0).nonzero().squeeze(1)
        if len(empty):
            far = sim.topk(len(empty), largest=False).indices
            C[empty] = X[far].float()
        return C, len(empty)

    for it in range(iters):
        a, sim = assign(C)
        sums = torch.zeros(K, D, device=X.device)
        for i in range(0, N, chunk):
            sums.index_add_(0, a[i:i + chunk], X[i:i + chunk].float())
        cnt = torch.bincount(a, minlength=K)
        newC = F.normalize(sums, dim=1)
        newC[cnt == 0] = C[cnt == 0]
        C, ne = reseed(newC, a, sim)
        print(f"  kmeans iter {it + 1}/{iters}: empty={ne}", flush=True)
    # final: reseed + reassign until no cluster is empty
    for _ in range(10):
        a, sim = assign(C)
        C, ne = reseed(C, a, sim)
        if ne == 0:
            break
    a, sim = assign(C)
    sizes = torch.bincount(a, minlength=K).cpu()
    return C, sizes, int((sizes == 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/pretrain/manifest.csv")
    ap.add_argument("--ckpt", default="checkpoints/usfm_vitb.pth")
    ap.add_argument("--out", default="checkpoints/prototypes_usfm.pt")
    ap.add_argument("--k-img", type=int, default=4096)
    ap.add_argument("--k-patch", type=int, default=8192)
    ap.add_argument("--patches-per-image", type=int, default=16)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()

    mpath = Path(args.manifest)
    with open(mpath, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["orig_split"] != "test" and not r["benchmark_overlap"].strip()]
    if args.limit:
        random.Random(args.seed).shuffle(rows)
        rows = rows[:args.limit]
    paths = [r["path"] for r in rows]
    print(f"pool: {len(paths)} images", flush=True)

    dev = torch.device("cuda")
    teacher, _ = build_usfm_teacher(args.ckpt, arch="pretrain")
    teacher = teacher.to(dev).eval()
    dl = DataLoader(PoolDataset(mpath.parent, paths, 224), batch_size=args.batch_size,
                    num_workers=args.workers, shuffle=False)
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    img_feats, patch_feats = [], []
    with torch.no_grad():
        for bi, x in enumerate(dl):
            x = x.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = teacher.forward_intermediates(x, layers=(11,))
            tok = final_normed_tokens(teacher, out["feats"][-1].float())  # [B,768,14,14]
            B, D = tok.shape[:2]
            tok = tok.flatten(2).transpose(1, 2)  # [B,196,768]
            img_feats.append(F.normalize(out["mean_patch"].float(), dim=-1).half().cpu())
            idx = torch.stack([torch.randperm(tok.shape[1], generator=g)[:args.patches_per_image] for _ in range(B)]).to(dev)
            sel = torch.gather(tok, 1, idx[..., None].expand(-1, -1, D))
            patch_feats.append(F.normalize(sel.reshape(-1, D), dim=-1).half().cpu())
            if bi % 20 == 0:
                print(f"  batch {bi}/{len(dl)} t={time.time() - t0:.0f}s", flush=True)
    img = torch.cat(img_feats)
    patch = torch.cat(patch_feats)
    print(f"features: img {tuple(img.shape)} patch {tuple(patch.shape)} t={time.time() - t0:.0f}s", flush=True)
    del teacher

    print("k-means (image)", flush=True)
    Ci, si, ei = spherical_kmeans(img.to(dev), args.k_img, args.iters, seed=args.seed)
    print("k-means (patch)", flush=True)
    Cp, sp, ep = spherical_kmeans(patch.to(dev), args.k_patch, args.iters, seed=args.seed)
    stats = lambda s: dict(min=int(s.min()), median=float(s.median()), max=int(s.max()))
    meta = dict(n_images=len(img), n_patches=len(patch), k_img=Ci.shape[0], k_patch=Cp.shape[0],
                iters=args.iters, patches_per_image=args.patches_per_image, seed=args.seed,
                teacher_ckpt=args.ckpt, feature="final-normed tokens / mean_patch",
                empty_img=ei, empty_patch=ep, size_stats_img=stats(si), size_stats_patch=stats(sp), seconds=time.time() - t0)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"img": Ci.cpu(), "patch": Cp.cpu(), "meta": meta}, args.out)
    print(meta, flush=True)
    print(f"saved {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
