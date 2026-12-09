"""Build data/pretrain from data/raw (re-runnable).

  uv run --no-project --with pillow,numpy,opencv-python-headless,tqdm python -I \
      scripts/download/build_pretrain_pool.py DATA_ROOT [--sources a,b] [--max-frames N]

Output (DATA_ROOT/pretrain):
  images/<source>/<sha1[:16]>.png   8-bit grayscale (mode L), shorter side resized to 256
  manifest.csv  path,source,orig_path,orig_split,width,height,benchmark_overlap   (width/height = output size)
  stats.json    per-source counts
Raw data is untrusted: only decoded with Pillow/OpenCV, never executed. Nested archives are extracted with
a path-checked zipfile / bsdtar into <archive>_x/ directories.

Splits: orig_split in {train,val,test,unknown}. 'unknown' means the dataset ships no official split.
"""
import argparse, csv, hashlib, io, json, os, re, subprocess, sys, zipfile, zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

SHORT = 256
MIN_SIDE = 64
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VID_EXT = {".avi", ".mp4", ".mov"}
MASKISH = re.compile(r"(^|[\\/_\-. ])(mask|masks|label|labels|seg|segmentation|segmentations|annotation|annotations|gt|groundtruth|ground truth|lesion|overlay|contour)([\\/_\-. ]|$)", re.I)


# ----------------------------------------------------------------------------- helpers
def safe_extract_nested(src_dir: Path):
    """Extract archives nested inside raw/<source> into sibling '<archive>_x' dirs (idempotent)."""
    for _ in range(3):
        new = False
        for p in sorted(src_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".zip", ".rar", ".7z"):
                continue
            if "__MACOSX" in p.parts:
                continue
            out = p.with_name(p.stem + "_x")
            if out.exists():
                continue
            out.mkdir()
            try:
                if p.suffix.lower() == ".zip" and zipfile.is_zipfile(p):
                    root = out.resolve()
                    with zipfile.ZipFile(p) as z:
                        for m in z.infolist():
                            t = (out / m.filename).resolve()
                            if root not in t.parents and t != root:
                                continue
                            z.extract(m, out)
                else:
                    subprocess.run(["tar", "-xf", str(p), "-C", str(out)], check=True, capture_output=True)
                new = True
            except Exception as e:
                print("  nested extract failed", p, e)
        if not new:
            break


def read_mha(path):
    raw = Path(path).read_bytes()
    i = raw.index(b"ElementDataFile")
    j = raw.index(b"\n", i) + 1
    hdr = dict(l.split(" = ", 1) for l in raw[:j].decode("latin1").replace("\r", "").split("\n") if " = " in l)
    dims = [int(x) for x in hdr["DimSize"].split()]
    ch = int(hdr.get("ElementNumberOfChannels", "1"))
    dt = {"MET_UCHAR": "u1", "MET_CHAR": "i1", "MET_USHORT": "<u2", "MET_SHORT": "<i2", "MET_FLOAT": "<f4"}[hdr["ElementType"]]
    data = raw[j:]
    if hdr.get("CompressedData", "False") == "True":
        data = zlib.decompress(data)
    a = np.frombuffer(data, dtype=dt)
    shape = dims[::-1] + ([ch] if ch > 1 else [])
    a = a.reshape(shape)
    while a.ndim > 2 and a.shape[0] == 1:
        a = a[0]
    return a


def to_gray_u8(a):
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[2] > 4:   # channel-first (e.g. MetaImage Z=3)
        a = np.moveaxis(a, 0, -1)
    if a.ndim == 3:
        if a.shape[2] == 4:
            a = a[..., :3]
        if a.shape[2] >= 3:
            a = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])
        else:
            a = a[..., 0]
    if a.dtype != np.uint8:
        a = a.astype(np.float32)
        lo, hi = float(a.min()), float(a.max())
        a = (a - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(a)
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def pil_to_gray(im):
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        return to_gray_u8(np.array(im))
    if im.mode in ("P", "PA"):
        im = im.convert("RGB")
    if im.mode in ("RGBA", "LA"):
        im = im.convert("RGB") if im.mode == "RGBA" else im.convert("L")
    return np.array(im.convert("L"))


def resize_short(g):
    h, w = g.shape
    s = SHORT / min(h, w)
    nw, nh = (SHORT, round(h * s)) if w < h else (round(w * s), SHORT)
    return np.array(Image.fromarray(g).resize((nw, nh), Image.BICUBIC if s > 1 else Image.LANCZOS))


# ----------------------------------------------------------------------------- per-source specs
def split_from_path(rel):
    t = re.split(r"[\\/_\-. ]+", rel.lower())
    for key, val in (("test", "test"), ("testing", "test"), ("val", "val"), ("valid", "val"), ("validation", "val"),
                     ("train", "train"), ("training", "train"), ("trainval", "train")):
        if key in t:
            return val
    return "unknown"


def files(root, exts=IMG_EXT):
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in exts and "__MACOSX" not in p.parts)


def enum_generic(raw, name, exclude_mask=True):
    out = []
    for p in files(raw / name):
        rel = p.relative_to(raw / name).as_posix()
        if exclude_mask and MASKISH.search(rel):
            continue
        out.append((p, split_from_path(rel)))
    return out


def enum_fetal_planes(raw, name):
    base = raw / name / "FETAL_PLANES_ZENODO"
    sp = {}
    with open(base / "FETAL_PLANES_DB_data.csv", newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            sp[r["Image_name"].strip()] = "train" if r["Train "].strip() == "1" else "test"
    return [(p, sp.get(p.stem, "unknown")) for p in files(base / "Images")]


def enum_aul(raw, name):
    return [(p, "unknown") for p in files(raw / name) if p.parent.name == "image"]


def enum_busbra(raw, name):
    base = raw / name
    return [(p, "unknown") for p in files(base) if p.parent.name == "Images"]


def enum_psfhs(raw, name):
    return [(p, "unknown") for p in files(raw / name, {".mha"}) if p.parent.name == "image_mha"]


def enum_tn3k(raw, name):
    base = raw / name
    out = []
    for p in files(base):
        rel = p.relative_to(base).as_posix()
        if "/tn3k/trainval-image/" in rel:
            out.append((p, "train"))        # includes the official val folds (trainval-fold*.json)
        elif "/tn3k/test-image/" in rel:
            out.append((p, "test"))
    return out


def enum_tg3k(raw, name):   # TG3K thyroid-gland images ship inside the TN3K archive; separate source
    base = raw / "tn3k"
    return [(p, "unknown") for p in files(base) if "/tg3k/thyroid-image/" in p.relative_to(base).as_posix()]


def enum_ddti(raw, name):   # DDTI (TNSCUI-format re-release) ships inside the TN3K archive
    base = raw / "tn3k"
    return [(p, "unknown") for p in files(base) if "/DDTI_x/1_or_data/image/" in p.relative_to(base).as_posix()]


def enum_videos(raw, name, split_fn=lambda rel: "unknown"):
    out = []
    for p in files(raw / name, VID_EXT):
        out.append((p, split_fn(p.relative_to(raw / name).as_posix())))
    return out


SPECS = {
    "m2us": (lambda r, n: enum_m2us(r, n), "image", 0), "m2us_val": (lambda r, n: enum_m2us(r, n), "image", 0), "m2us_test": (lambda r, n: enum_m2us(r, n), "image", 0),
    # name: (enumerator, kind, frames_per_video)
    "fetal_planes": (enum_fetal_planes, "image", 0),
    "aul": (enum_aul, "image", 0),
    "busbra": (enum_busbra, "image", 0),
    "psfhs": (enum_psfhs, "mha", 0),
    "tn3k": (enum_tn3k, "image", 0),
    "tg3k": (enum_tg3k, "image", 0),
    "ddti": (enum_ddti, "image", 0),
    "intrapartum_video": (lambda r, n: enum_videos(r, n, split_from_path), "video", 12),
    "lus_ab": (lambda r, n: enum_videos(r, n), "video", 8),
}
# Anything else registered in EXTRA_GENERIC uses the generic image enumerator (mask-ish paths excluded).
EXTRA_GENERIC = ["busi", "mmotu",  "pcosgen_train", "pcosgen_test", "focus", "fugc",
                 "cubs", "uf1990", "stmus", "gist514", "luss"]
FORCE_SPLIT = {"m2us": "train", "m2us_val": "val", "m2us_test": "test", "pcosgen_train": "train", "pcosgen_test": "test"}
SOURCE_RAWDIR = {"tg3k": "tn3k", "ddti": "tn3k"}


def enum_m2us(raw, name):
    """M2-US is an aggregate of many public datasets. Each sub-dataset becomes its own `source` (m2us__<slug>)."""
    base = raw / name
    out = []
    for p in files(base):
        rel = p.relative_to(base).as_posix()
        if MASKISH.search(rel) or "/csv_files/" in rel:
            continue
        parts = rel.split("/")           # <split>/<split>/<Task>/<Level>/<Subset>/...
        if len(parts) < 6:
            continue
        slug = re.sub(r"[^A-Za-z0-9]+", "_", parts[4]).strip("_")[:48]
        out.append((p, None, "m2us__" + slug))
    return out


# sub-datasets that are (re-releases of) benchmark datasets in vendor/TinyUSFM/readme.md: downstream test images may leak
BENCH_PATTERNS = [
    (r"tn3k", "TN3K"), (r"bus.?bra", "BUSBRA"), (r"breast_ultrasound_images_780|dataset_busi|busi(?!_whu)", "BUSI"),
    (r"fetal_planes", "FetalPlanes"), (r"psfhs|fh.?ps", "FH-PS-AoP"), (r"camus", "CAMUS"),
    (r"ovarian", "MMOTU"), (r"uterine_fibroid", "UF1990"), (r"common_carotid|cca", "CUBS?"),
    (r"thyroid_nodule_detection", "TN5000(not-benchmark)"), (r"ddti", "DDTI"), (r"liver|aul", "AUL?"),
]


def bench_overlap(label):
    if not label.startswith("m2us__"):
        return ""
    for pat, nm in BENCH_PATTERNS:
        if re.search(pat, label[6:].lower()):
            return nm
    return ""


# ----------------------------------------------------------------------------- worker
def process(job):
    """job = (path, kind, nframes) -> list of (frame_tag, sha1, png_bytes|None, w, h, status)"""
    path, kind, nframes = job
    res = []
    try:
        if kind == "image":
            b = Path(path).read_bytes()
            h = hashlib.sha1(b).hexdigest()
            with Image.open(io.BytesIO(b)) as im:
                im.load()
                g = pil_to_gray(im)
            frames = [("", h, g)]
        elif kind == "mha":
            b = Path(path).read_bytes()
            h = hashlib.sha1(b).hexdigest()
            frames = [("", h, to_gray_u8(read_mha(path)))]
        else:
            import cv2
            cap = cv2.VideoCapture(str(path))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n <= 0:
                return [("", None, None, 0, 0, "corrupt")]
            idx = sorted(set(np.linspace(0, n - 1, nframes + 2)[1:-1].astype(int).tolist())) if n > nframes else list(range(n))
            frames = []
            for i in idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, fr = cap.read()
                if not ok:
                    continue
                g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                frames.append((f"_f{i}", hashlib.sha1(g.tobytes()).hexdigest(), g))
            cap.release()
            if not frames:
                return [("", None, None, 0, 0, "corrupt")]
        for tag, h, g in frames:
            if g.ndim != 2 or min(g.shape) < MIN_SIDE:
                res.append((tag, h, None, 0, 0, "small")); continue
            if g.max() - g.min() < 3:
                res.append((tag, h, None, 0, 0, "blank")); continue
            if np.count_nonzero(np.bincount(g.ravel(), minlength=256)) <= 6:
                res.append((tag, h, None, 0, 0, "maskish")); continue
            r = resize_short(g)
            dh = np.array(Image.fromarray(r).resize((9, 8), Image.BOX)).astype(np.int16)
            ph = int("".join("1" if v else "0" for v in (dh[:, 1:] > dh[:, :-1]).ravel()), 2)
            buf = io.BytesIO()
            Image.fromarray(r, "L").save(buf, "PNG", optimize=False)
            res.append((tag, h, buf.getvalue(), r.shape[1], r.shape[0], "ok", ph))
    except Exception as e:
        return [("", None, None, 0, 0, "corrupt")]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("--sources", default="")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    root = Path(a.data_root); raw = root / "raw"; out = root / "pretrain"
    names = a.sources.split(",") if a.sources else [n for n in [x for x in list(SPECS) + EXTRA_GENERIC if not x.startswith("m2us")] + ["m2us", "m2us_val", "m2us_test"] if (raw / SOURCE_RAWDIR.get(n, n)).exists()]
    (out / "images").mkdir(parents=True, exist_ok=True)

    rows, stats, seen, phseen = [], {}, {}, {}
    # Fixed source order => deterministic dedup (first source in this order wins).
    for name in names:
        rd = SOURCE_RAWDIR.get(name, name)
        if not (raw / rd).exists():
            print("skip (not downloaded):", name); continue
        safe_extract_nested(raw / rd)
        spec = SPECS.get(name)
        enum, kind, nfr = spec if spec else (None, "image", 0)
        items = enum(raw, name) if enum else enum_generic(raw, name)
        items = [(it + (name,))[:3] if len(it) == 2 else it for it in items]
        if name in FORCE_SPLIT:
            items = [(p, FORCE_SPLIT[name], lab) for p, _, lab in items]
        items = [(p, sp or "unknown", lab) for p, sp, lab in items]
        jobs = [(str(p), kind, nfr) for p, _, _ in items]
        with ProcessPoolExecutor(a.workers) as ex:
            for (p, split, lab), res in zip(items, ex.map(process, jobs, chunksize=16)):
                st = stats.setdefault(lab, Counter())
                st["found"] += 1
                (out / "images" / lab).mkdir(parents=True, exist_ok=True)
                for r in res:
                    tag, h, png, w, hh, status = r[:6]
                    if status != "ok":
                        st[status] += 1; continue
                    ph = r[6]
                    if h in seen:
                        st["duplicate"] += 1; continue
                    if lab.startswith("m2us__") and phseen.get(ph, lab) != lab:
                        st["dup_phash_other_source"] += 1; continue
                    seen[h] = lab; phseen.setdefault(ph, lab)
                    rel = f"images/{lab}/{h[:16]}.png"
                    dst = out / rel
                    if not dst.exists():
                        dst.write_bytes(png)
                    rows.append((rel, lab, p.relative_to(raw).as_posix() + tag, split, w, hh, bench_overlap(lab)))
                    st["taken"] += 1; st["split_" + split] += 1
        print(name, flush=True)
    stats = {k: dict(v) for k, v in stats.items()}
    for k, v in stats.items():
        print(k, v)

    if not a.sources:   # full run: drop image files left over from earlier partial runs so manifest == disk
        keep = {out / r[0] for r in rows}
        for f in (out / "images").rglob("*.png"):
            if f not in keep:
                f.unlink()
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "source", "orig_path", "orig_split", "width", "height", "benchmark_overlap"])
        w.writerows(rows)
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print("TOTAL", len(rows))


if __name__ == "__main__":
    main()
