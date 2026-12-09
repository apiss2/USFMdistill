"""Download + safely extract sources into data/raw/<name>/. Usage:
  uv run --no-project --with requests,gdown,tqdm python scripts/download/download.py DATA_ROOT [name ...]
Archives are untrusted: extracted with zipfile (path-checked) or bsdtar; nothing is executed.
"""
import sys, os, zipfile, subprocess, shutil, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
sys.path.insert(0, str(Path(__file__).parent))
from sources import SOURCES

def _part(url, a, b, pf, tries=8):
    if pf.exists() and pf.stat().st_size == b - a + 1:
        return
    for t in range(tries):
        try:
            with requests.get(url, headers={"Range": f"bytes={a}-{b}"}, stream=True, timeout=60) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"range not honored: {r.status_code}")
                tmp = pf.with_suffix(".tmp")
                with open(tmp, "wb") as f:
                    for c in r.iter_content(1 << 20):
                        f.write(c)
                if tmp.stat().st_size != b - a + 1:
                    raise RuntimeError("short part")
                tmp.rename(pf); return
        except Exception as e:
            time.sleep(2 * (t + 1)); err = e
    raise err

def fetch(url, dst, workers=12, chunk=16 << 20):
    """Parallel ranged download (resumable at chunk granularity); falls back to a single stream."""
    dst = Path(dst)
    if dst.exists():
        return
    h = requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60)
    h.close()
    total = None
    if h.status_code == 206 and "Content-Range" in h.headers:
        total = int(h.headers["Content-Range"].split("/")[-1])
    if total is None or total < 2 * chunk:
        tmp = dst.with_suffix(dst.suffix + ".part")
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for c in r.iter_content(1 << 20):
                    f.write(c)
        tmp.rename(dst); return
    pdir = dst.with_name(dst.name + ".parts"); pdir.mkdir(exist_ok=True)
    rngs = [(a, min(a + chunk, total) - 1) for a in range(0, total, chunk)]
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(_part, url, a, b, pdir / f"{i:05d}") for i, (a, b) in enumerate(rngs)]
        for i, f in enumerate(futs):
            f.result()
    tmp = dst.with_suffix(dst.suffix + ".part")
    with open(tmp, "wb") as out:
        for i in range(len(rngs)):
            with open(pdir / f"{i:05d}", "rb") as f:
                shutil.copyfileobj(f, out)
    assert tmp.stat().st_size == total
    tmp.rename(dst); shutil.rmtree(pdir)

def safe_unzip(zp, out):
    out = Path(out).resolve()
    with zipfile.ZipFile(zp) as z:
        for m in z.infolist():
            t = (out / m.filename).resolve()
            if out not in t.parents and t != out:
                print("  skipping unsafe member", m.filename); continue
            z.extract(m, out)

def extract(path, out):
    out.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(path):
        safe_unzip(path, out)
    else:
        subprocess.run(["tar", "-xf", str(path), "-C", str(out)], check=True)

def main():
    root = Path(sys.argv[1]); names = sys.argv[2:] or list(SOURCES)
    for n in names:
        s = SOURCES[n]; raw = root / "raw" / n; dl = root / "downloads" / n
        done = raw / ".done"
        if done.exists():
            print(n, "already done"); continue
        dl.mkdir(parents=True, exist_ok=True)
        print("==", n, flush=True)
        try:
            for fname, loc in s["files"]:
                kind, _, arg = loc.partition(":")
                if kind == "url":
                    fetch(arg, dl / fname)
                elif kind == "gdrive_file":
                    import gdown
                    if not (dl / fname).exists():
                        gdown.download(id=arg, output=str(dl / fname), quiet=True)
                elif kind == "gdrive_folder":
                    import gdown
                    gdown.download_folder(id=arg, output=str(dl / fname), quiet=True)
            # extract
            raw.mkdir(parents=True, exist_ok=True)
            for p in sorted(dl.iterdir()):
                if p.name.endswith('.parts'):
                    raise RuntimeError('incomplete ' + p.name)
                if p.is_dir():
                    shutil.copytree(p, raw / p.name, dirs_exist_ok=True)
                    for q in list((raw / p.name).rglob("*")):
                        if q.is_file() and (zipfile.is_zipfile(q) or q.suffix.lower() in (".rar", ".7z")):
                            extract(q, q.with_name(q.stem + "_x"))
                elif p.suffix == ".part":
                    raise RuntimeError("incomplete " + p.name)
                else:
                    extract(p, raw / p.stem)
            done.write_text("ok")
        except Exception as e:
            print("FAILED", n, type(e).__name__, e, flush=True)

if __name__ == "__main__":
    main()
