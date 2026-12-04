"""AMI trap detections on ERDA re-classified at order level by the ToL order classifier (dev/123), written back as one
new row per detection in the snapshot parquets (owner, 2026-11-30).

Data (ERDA, `sftp erda`): /ecos-snapshot/data/ami/detections/snapshot_<project>_<country>_<year>_<version>.parquet.
Each version of a series repeats its detections and adds algorithms, so `fetch` takes the latest version of each
series. One row per (detection, algorithm, rank); Kim Bjerge's order model is algorithm `mcc24` (one row per
detection, his 16 labels with ids 0-15), and its rows are the template for ours. A detection's full image is its `url`
with the share id replaced by the one in $AMI_ERDA_SHARE (kept out of this public repository); the crop is
image[y1:y2, x1:x2] (checked by eye on 2026-11-30).

    python -I dev/124_ami_erda.py fetch                                  # latest snapshot of each series -> DATA
    python -I dev/124_ami_erda.py plan [--years 2024,2025]               # one row per detection, grouped by image
    python -I dev/124_ami_erda.py sample --images 300 --out S            # crops, sharpness, contact sheets (blur rule)
    python -I dev/124_ami_erda.py run --release R --order O --out OUT [--limit-images N] [--files a,b]   # GPU
    python -I dev/124_ami_erda.py merge --out OUT                        # snapshots + our rows -> OUT/<zip>

`run` is a producer-consumer pipeline in which every queue has a size limit, so no stage runs ahead of the others by
more than a few batches:
  feeder thread  -> task queue (images: url and its detections' boxes)
  worker processes: download (at most 16 at once over all workers: ERDA's limit), decode, cut each crop, pad and read
                    it (dev/123 read_crop), measure its sharpness -> crop queue
  batcher thread -> batches of crops -> main thread: dev/123 Model on the GPU, then combine (labels)
  writer thread  -> one parquet part per chunk of images, written once all of the chunk's detections are in.
A part already on disk is skipped on restart. Progress (images/s, crops/s, MB/s, queue fill, GPU busy share,
failures) is printed every 30 s and appended to OUT/progress.jsonl.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker process
    os.environ.setdefault(_v, "1")

import argparse
import importlib.util
import io
import json
import multiprocessing as mp
import queue
import re
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AMI_ERDA_DATA", "/data/datasets/ami_erda"))
ERDA_DIR = "/ecos-snapshot/data/ami/detections"
SNAP = re.compile(r"^snapshot_(.+)_(20\d\d)_v?(\d\d)\.(\d\d)\.(\d+)\.parquet$")
MAX_DOWNLOADS = 16                       # ERDA's limit on concurrent downloads
ALGO = "lepinet-tolv2"
DET_COLS = ["detectionid", "url", "x1", "x2", "y1", "y2"]


def _dev(name, file):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def oc():
    return _dev("order_classifier", "123_order_classifier.py")


def effective_cpus() -> int:
    """CPUs this process may use: the cgroup quota inside a UCloud job (os.cpu_count and the affinity mask report the
    host's 256 there; AGENTS.md), else the affinity mask."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    return len(os.sched_getaffinity(0))


def share_url(url: str, share: str, project: str | None = None) -> str:
    """The image's URL through the given share. That share's root holds one folder per project (abms, avjf, ias,
    mambo), and most source URLs start with it; two older source shares (avjf 2024, ias 2024) start at the year
    instead, and through the given share those paths 404 unless the project folder is put in front (2026-12-01:
    1.31 M crops of lepinet-ami-full; both forms return 200 with it)."""
    head, rest = re.match(r"(.*?share_redirect/)[^/]+/(.*)", url).groups()
    if project and re.match(r"20\d\d/", rest):
        rest = f"{project}/{rest}"
    return f"{head}{share}/{rest}"


def project_of(stem: str) -> str:
    """snapshot_<project>_<site...>_<year>_v<version> -> project."""
    return stem.split("_")[1]


def _share() -> str:
    s = os.environ.get("AMI_ERDA_SHARE", "")
    assert re.fullmatch(r"[A-Za-z0-9]{6,32}", s), "set AMI_ERDA_SHARE to the ERDA share id for the full images"
    return s


# ------------------------------------------------------------------------------------------------ fetch, plan
def latest(names: list[str]) -> list[str]:
    """The latest version (highest trailing counter) of each (project_country, year) series."""
    best = {}
    for n in names:
        m = SNAP.match(n)
        if m:
            key, ver = (m.group(1), m.group(2)), int(m.group(5))
            if key not in best or ver > best[key][0]:
                best[key] = (ver, n)
    return sorted(n for _, n in best.values())


def fetch(a):
    import subprocess
    ls = subprocess.run(["sftp", "-b", "-", "erda"], input=f"cd {ERDA_DIR}\nls -1\n", capture_output=True, text=True,
                        timeout=300, check=True).stdout.split()
    keep = latest([n for n in ls if n.endswith(".parquet")])
    dst = DATA / "detections"
    dst.mkdir(parents=True, exist_ok=True)
    todo = [n for n in keep if not (dst / n).exists()]
    print(f"{len(keep)} series (latest versions of {sum(n.endswith('.parquet') for n in ls)} files); {len(todo)} to get")
    if todo:
        cmds = f"cd {ERDA_DIR}\nlcd {dst}\n" + "".join(f"get {n}\n" for n in todo)
        subprocess.run(["sftp", "-b", "-", "erda"], input=cmds, text=True, timeout=7200, check=True)
    stale = sorted(p.name for p in dst.glob("snapshot_*.parquet") if p.name not in keep)
    if stale:
        print("older versions present (not used):", stale)


def snapshots(years=None) -> list[Path]:
    files = sorted((DATA / "detections").glob("snapshot_*.parquet"))
    keep = set(latest([p.name for p in files]))
    out = [p for p in files if p.name in keep]
    if years:
        out = [p for p in out if SNAP.match(p.name).group(2) in years]
    return out


def plan(a):
    """One row per detection (Kim's mcc24 rows), sorted by image url: DATA/work/<stem>.parquet."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    years = set(a.years.split(",")) if a.years else None
    wdir = DATA / "work"
    wdir.mkdir(parents=True, exist_ok=True)
    tot_d = tot_i = 0
    for f in snapshots(years):
        t = pq.read_table(f, columns=["algorithm", *DET_COLS])
        t = t.filter(pc.equal(t["algorithm"], "mcc24")).drop(["algorithm"])
        d = t.to_pandas()
        assert d.detectionid.is_unique, f
        d = d.sort_values(["url", "detectionid"], kind="stable").reset_index(drop=True)
        for c in ("x1", "x2", "y1", "y2"):
            d[c] = d[c].astype("int32")
        d.to_parquet(wdir / f"{f.stem}.parquet", index=False)
        tot_d += len(d)
        tot_i += d.url.nunique()
        print(f"{f.stem}: {len(d):,} detections, {d.url.nunique():,} images", flush=True)
    print(f"total: {tot_d:,} detections in {tot_i:,} images; years {sorted(years) if years else 'all'}")


def work_files(files: str | None, years: str | None = None) -> list[Path]:
    ws = sorted((DATA / "work").glob("snapshot_*.parquet"))
    if years:
        ws = [w for w in ws if SNAP.match(w.name).group(2) in set(years.split(","))]
    if files:
        want = set(files.split(","))
        ws = [w for w in ws if w.stem in want or w.name in want]
    assert ws, "no work files (run `plan`)"
    return ws


# ------------------------------------------------------------------------------------------------ workers
def _session():
    import requests
    from requests.adapters import HTTPAdapter
    s = requests.Session()
    s.mount("https://", HTTPAdapter(pool_connections=2, pool_maxsize=2, max_retries=0))
    return s


def download(sess, url: str, sem, timeout: float = 60, tries: int = 6) -> tuple[bytes | None, str]:
    """The image's bytes, holding one of the 16 download slots only while transferring; retries with backoff on
    network errors, 429 and 5xx. Returns (bytes or None, status)."""
    status = ""
    for k in range(tries):
        try:
            with sem:
                r = sess.get(url, timeout=timeout)
                body = r.content if r.status_code == 200 else None
            if body is not None:
                return body, "ok"
            status = f"http {r.status_code}"
            if r.status_code not in (429, 500, 502, 503, 504):
                return None, status
        except Exception as e:  # noqa: BLE001 - network errors of any kind are retried
            status = f"{type(e).__name__}"
        time.sleep(min(2 ** k, 30))
    return None, status


def crops_of(img: np.ndarray, boxes: np.ndarray):
    """Cut each box (x1, x2, y1, y2: the crop's diagonal) out of an HWC image, clamped to its bounds; read and
    measure each crop. Returns (uint8 [k, 3, 256, 256], float32 [k, 2] sharpness, list of per-crop status)."""
    O = oc()
    h, w = img.shape[:2]
    px = np.zeros((len(boxes), 3, O.READ, O.READ), np.uint8)
    sh = np.full((len(boxes), 2), np.nan, np.float32)
    st = []
    for i, (x1, x2, y1, y2) in enumerate(boxes):
        x1, x2 = max(0, min(int(x1), w)), max(0, min(int(x2), w))
        y1, y2 = max(0, min(int(y1), h)), max(0, min(int(y2), h))
        if x2 - x1 < 2 or y2 - y1 < 2:
            st.append("empty box")
            continue
        c = img[y1:y2, x1:x2]
        px[i] = O.read_crop(c)
        sh[i] = O.sharpness(c)
        st.append("ok")
    return px, sh, st


def worker(task_q, crop_q, sem, share, counters):
    from PIL import Image
    sess = _session()
    while True:
        task = task_q.get()
        if task is None:
            crop_q.put(None)
            return
        key, url, dets, boxes = task
        t0 = time.time()
        body, status = download(sess, share_url(url, share, project_of(key[0])), sem)
        t1 = time.time()
        if body is None:
            crop_q.put((key, dets, None, None, [f"download: {status}"] * len(dets), 0, t1 - t0, 0.0))
            continue
        try:
            with Image.open(io.BytesIO(body)) as im:
                img = np.asarray(im.convert("RGB"), dtype=np.uint8)
            px, sh, st = crops_of(img, boxes)
        except Exception as e:  # noqa: BLE001 - a corrupt image fails its detections, not the run
            crop_q.put((key, dets, None, None, [f"decode: {type(e).__name__}"] * len(dets), len(body), t1 - t0, 0.0))
            continue
        crop_q.put((key, dets, px, sh, st, len(body), t1 - t0, time.time() - t1))


# ------------------------------------------------------------------------------------------------ run
def _chunks(w: Path, chunk_images: int, limit_images: int | None):
    import pandas as pd
    d = pd.read_parquet(w)
    urls = d.url.unique()
    if limit_images is not None:
        urls = urls[:limit_images]
        d = d[d.url.isin(set(urls))]
    img_of = {u: k for k, u in enumerate(urls)}
    d = d.assign(img=d.url.map(img_of))
    for c in range(0, len(urls), chunk_images):
        yield c // chunk_images, d[(d.img >= c) & (d.img < c + chunk_images)]


def run(a):
    import pandas as pd
    O = oc()
    share = _share()
    out = Path(a.out)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("fork")              # workers are forked before CUDA is touched
    task_q, crop_q = ctx.Queue(maxsize=a.workers * 2), ctx.Queue(maxsize=a.crop_queue)
    sem = ctx.BoundedSemaphore(MAX_DOWNLOADS)
    counters = None
    procs = [ctx.Process(target=worker, args=(task_q, crop_q, sem, share, counters), daemon=True) for _ in range(a.workers)]
    for p in procs:
        p.start()

    # the work, chunk by chunk; parts on disk are skipped
    plan_ = []                                # (key, frame) for chunks to do
    remaining = a.limit_images
    for w in work_files(a.files, a.years):
        for ci, frame in _chunks(w, a.chunk_images, remaining):
            part = out / "parts" / w.stem / f"chunk_{ci:05d}.parquet"
            if not part.exists() and len(frame):
                plan_.append(((w.stem, ci), frame))
        if remaining is not None:
            remaining -= len(pd.read_parquet(w, columns=["url"]).url.unique()[:remaining])
            if remaining <= 0:
                break
    need = {key: len(frame) for key, frame in plan_}
    n_img = sum(frame.img.nunique() for _, frame in plan_)
    print(f"{len(plan_)} chunks, {sum(need.values()):,} detections, {n_img:,} images to do; {a.workers} workers, "
          f"{MAX_DOWNLOADS} download slots", flush=True)

    def feeder():
        for key, frame in plan_:
            for url, g in frame.groupby("img", sort=True):
                task_q.put((key, g.url.iloc[0], g.detectionid.tolist(), g[["x1", "x2", "y1", "y2"]].to_numpy(np.int32)))
        for _ in procs:
            task_q.put(None)

    model = O.Model(a.release, order=a.order, device=a.device)
    model.dim = int(model.direction.shape[1])
    if a.kim_ref:   # nearest of Kim's labelled crops (trap resolution), from `dev/123 embed-kim` on the same release
        kz = np.load(a.kim_ref)
        assert str(kz["trunk_sha256"]) == str(model.release_sha or ""), "kim-ref was embedded with another release"
        kl = pd.read_csv(a.kim_index, keep_default_na=False).label.to_numpy()
        assert len(kl) == len(kz["emb"])
        model.set_reference(kz["emb"], kl)
    raw = None
    if a.raw_weights:   # an untrained DINOv3 trunk (dev/125's read and precision), for the joined order head
        import timm
        import torch
        raw = timm.create_model(a.raw_model, pretrained=True, num_classes=0,
                                pretrained_cfg_overlay={"file": str(a.raw_weights)}).eval().to(a.device)
        raw_mean = torch.tensor([0.485, 0.456, 0.406], device=a.device).view(1, 3, 1, 1)
        raw_std = torch.tensor([0.229, 0.224, 0.225], device=a.device).view(1, 3, 1, 1)

        def raw_forward(px):
            F = torch.nn.functional
            with torch.inference_mode():
                x = torch.as_tensor(px).to(a.device).float().div(255)
                grid = F.affine_grid(torch.eye(2, 3, device=a.device).expand(len(x), 2, 3), [len(x), 3, 224, 224],
                                     align_corners=True)
                x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=True)
                return raw((x - raw_mean) / raw_std).float().cpu().numpy()
    stats = {"img": 0, "crops": 0, "bytes": 0, "fail": 0, "gpu_s": 0.0, "dl_s": 0.0, "dec_s": 0.0}
    batch_q, write_q = queue.Queue(maxsize=3), queue.Queue(maxsize=8)

    def batcher():
        live, items, n = len(procs), [], 0
        while live:
            it = crop_q.get()
            if it is None:
                live -= 1
                continue
            key, dets, px, sh, st, nbytes, dl, dec = it
            stats["img"] += 1
            stats["bytes"] += nbytes
            stats["dl_s"] += dl
            stats["dec_s"] += dec
            if px is None:
                stats["fail"] += len(dets)
                write_q.put((key, dets, None, None, st))
                continue
            items.append(it)
            n += len(dets)
            if n >= a.batch:
                batch_q.put(items)
                items, n = [], 0
        if items:
            batch_q.put(items)
        batch_q.put(None)

    def writer():
        acc = {}
        while True:
            it = write_q.get()
            if it is None:
                break
            key, dets, res, sh, st = it
            acc.setdefault(key, []).append((dets, res, sh, st))
            if sum(len(x[0]) for x in acc[key]) == need[key]:
                rows, embs, raws = [], [], []
                for dets_, res_, sh_, st_ in acc.pop(key):
                    for i, d in enumerate(dets_):
                        ok = res_ is not None and st_[i] == "ok"
                        r = {"detectionid": d, "status": st_[i]}
                        if ok:
                            r.update({k: (v[i] if getattr(v[i], "ndim", 0) == 1 else v[i].item() if hasattr(v[i], "item") else v[i])
                                      for k, v in res_.items() if k not in ("emb", "raw")})
                            r["sharp_lap"], r["sharp_edge"] = float(sh_[i, 0]), float(sh_[i, 1])
                        if a.save_emb:
                            embs.append(res_["emb"][i] if ok else np.full(model.dim, np.nan, np.float16))
                        if raw is not None:
                            raws.append(res_["raw"][i] if ok else np.full(raw.num_features, np.nan, np.float16))
                        rows.append(r)
                part = out / "parts" / key[0] / f"chunk_{key[1]:05d}.parquet"
                part.parent.mkdir(parents=True, exist_ok=True)
                if a.save_emb:   # row k of the .emb.npy is row k of the part; written first, the part marks the chunk done
                    etmp = part.with_suffix(".emb.tmp")
                    with open(etmp, "wb") as fh:
                        np.save(fh, np.stack(embs).astype(np.float16))
                    etmp.rename(part.with_suffix(".emb.npy"))
                if raw is not None:   # the untrained trunk's features, row-aligned the same way
                    rtmp = part.with_suffix(".raw.tmp")
                    with open(rtmp, "wb") as fh:
                        np.save(fh, np.stack(raws).astype(np.float16))
                    rtmp.rename(part.with_suffix(".raw.npy"))
                tmp = part.with_suffix(".tmp")
                pd.DataFrame(rows).to_parquet(tmp, index=False)
                tmp.rename(part)
        assert not acc, f"incomplete chunks at the end: {list(acc)}"

    threads = [threading.Thread(target=f, daemon=True) for f in (feeder, batcher, writer)]
    for t in threads:
        t.start()
    t0 = last = time.time()
    log = open(out / "progress.jsonl", "a")
    while True:
        items = batch_q.get()
        if items is None:
            break
        px = np.concatenate([it[2] for it in items])
        sh = np.concatenate([it[3] for it in items])
        g0 = time.time()
        r = model.forward(px)
        c = O.combine(r["p_a"], r["mass"], sh, model.blur)
        stats["gpu_s"] += time.time() - g0
        res = {"labelid": c["labelid"], "label": np.array(O.LABELS, dtype=object)[c["labelid"]], "score": c["score"],
               "other_reason": c["other_reason"], "label16": c["label16"], "tol_inside_16": c["tol_inside"],
               "tol_outside_group": np.array(model.groups, dtype=object)[16 + r["mass"][:, 16:].argmax(1)],
               "tol_species": np.array(model.species_names, dtype=object)[r["sp_top"]], "tol_species_p": r["sp_p"],
               "tol_max_cos": r["max_cos"],
               # the two experts' probabilities over the 16 (float16), so the rule for Other can be changed after the GPU pass
               "p_order_head_16": r["p_a"].astype(np.float16), "tol_mass_16": r["mass"][:, :16].astype(np.float16)}
        if "ref_max_cos" in r:
            res["kim_max_cos"], res["kim_nn_label"] = r["ref_max_cos"], np.array(O.LABELS, dtype=object)[r["ref_label"]]
        if a.save_emb:
            res["emb"] = r["emb"].astype(np.float16)
        if raw is not None:
            g1 = time.time()
            res["raw"] = raw_forward(px).astype(np.float16)
            stats["gpu_s"] += time.time() - g1
        s = 0
        for key, dets, _, shi, st, *_ in items:
            k = len(dets)
            write_q.put((key, dets, {kk: v[s:s + k] for kk, v in res.items()}, shi, st))
            s += k
        stats["crops"] += len(px)
        now = time.time()
        if now - last > 30:
            last = now
            el = now - t0
            line = {"t": round(el), "img": stats["img"], "crops": stats["crops"], "img_s": round(stats["img"] / el, 1),
                    "crops_s": round(stats["crops"] / el, 1), "MB_s": round(stats["bytes"] / el / 1e6, 1),
                    "gpu_busy": round(stats["gpu_s"] / el, 3), "fail": stats["fail"], "task_q": task_q.qsize(),
                    "crop_q": crop_q.qsize(), "batch_q": batch_q.qsize(),
                    "dl_s_per_img": round(stats["dl_s"] / max(stats["img"], 1), 3),
                    "dec_s_per_img": round(stats["dec_s"] / max(stats["img"], 1), 3)}
            print(json.dumps(line), flush=True)
            log.write(json.dumps(line) + "\n")
            log.flush()
    write_q.put(None)
    threads[2].join()
    el = time.time() - t0
    summary = {"t": round(el), "img": stats["img"], "crops": stats["crops"], "img_s": round(stats["img"] / el, 1),
               "crops_s": round(stats["crops"] / el, 1), "MB_s": round(stats["bytes"] / el / 1e6, 1),
               "gpu_busy": round(stats["gpu_s"] / el, 3), "fail": stats["fail"], "workers": a.workers, "batch": a.batch,
               "device": a.device, "done": True}
    print(json.dumps(summary), flush=True)
    log.write(json.dumps(summary) + "\n")
    log.close()


# ------------------------------------------------------------------------------------------------ sample (blur rule)
def sample(a):
    """N images spread over the work files: every crop read and measured, kept as a small PNG, and contact sheets of the
    crops ordered by each sharpness measure, to choose the blur rule by eye. CPU only, at most 8 downloads at once."""
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    share = _share()
    out = Path(a.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    ws = work_files(a.files)
    per = max(1, a.images // len(ws))
    picks = []
    for w in ws:
        d = pd.read_parquet(w)
        urls = d.url.unique()
        for u in rng.choice(urls, size=min(per, len(urls)), replace=False):
            g = d[d.url == u]
            picks.append((w.stem, u, g.detectionid.tolist(), g[["x1", "x2", "y1", "y2"]].to_numpy(np.int32)))
    sem = threading.BoundedSemaphore(8)
    tls = threading.local()

    def one(p):
        stem, url, dets, boxes = p
        if not hasattr(tls, "s"):
            tls.s = _session()
        body, status = download(tls.s, share_url(url, share, project_of(stem)), sem)
        if body is None:
            return []
        with Image.open(io.BytesIO(body)) as im:
            img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        rows = []
        for d, (x1, x2, y1, y2) in zip(dets, boxes):
            c = img[max(0, y1):y2, max(0, x1):x2]
            if c.shape[0] < 5 or c.shape[1] < 5:
                continue
            lap, edge = oc().sharpness(c)
            Image.fromarray(c).save(out / "crops" / f"{d}.png")
            rows.append({"detectionid": d, "file": stem, "url": url, "w": c.shape[1], "h": c.shape[0], "lap": lap, "edge": edge,
                         "bytes": len(body)})
        return rows

    t0 = time.time()
    with ThreadPoolExecutor(8) as pool:
        rows = [r for rs in pool.map(one, picks) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(out / "sharpness.csv", index=False)
    mb = df.drop_duplicates("url").bytes.sum() / 1e6
    print(f"{len(picks)} images, {len(df):,} crops, {mb:.0f} MB in {time.time() - t0:.0f} s; "
          f"median {df.drop_duplicates('url').bytes.median() / 1e6:.2f} MB per image")
    contact_sheets(df, out)


def contact_sheets(df, out: Path, cell: int = 96, cols: int = 12, rows: int = 8):
    """For each measure, crops in sharpness order (blurriest first): sheets at chosen quantile bands, each crop labelled
    with its value, so a threshold can be read off."""
    from PIL import Image, ImageDraw
    for m, blurry_first in (("lap", True), ("edge", False)):
        d = df.dropna(subset=[m]).sort_values(m, ascending=blurry_first).reset_index(drop=True)
        n = len(d)
        for lo, hi in ((0, 0.01), (0.01, 0.03), (0.03, 0.06), (0.06, 0.10), (0.10, 0.20), (0.45, 0.55)):
            band = d.iloc[int(lo * n):max(int(hi * n), int(lo * n) + 1)]
            band = band.iloc[np.linspace(0, len(band) - 1, min(len(band), cols * rows)).astype(int)]
            sheet = Image.new("RGB", (cols * cell, rows * (cell + 14)), "white")
            dr = ImageDraw.Draw(sheet)
            for k, r in enumerate(band.itertuples()):
                im = Image.open(out / "crops" / f"{r.detectionid}.png")
                im.thumbnail((cell, cell))
                x, y = (k % cols) * cell, (k // cols) * (cell + 14)
                sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
                dr.text((x + 2, y + cell), f"{getattr(r, m):.3g}", fill="black")
            sheet.save(out / f"sheet_{m}_{int(lo * 100):02d}-{int(hi * 100):02d}pct.jpg", quality=85)
        q = d[m].quantile([0.01, 0.03, 0.06, 0.10, 0.20, 0.5]).round(4).to_dict()
        print(m, "quantiles (blurriest end first):", q)


# ------------------------------------------------------------------------------------------------ merge
def bumped(name: str, month: str | None = None) -> str:
    """The same series' next version, in the series' own convention v<YY>.<MM>.<counter>: the release month (default:
    this month) and the counter plus one (snapshot_x_2025_v26.11.4 -> v26.12.5 in December 2026)."""
    import datetime
    m = SNAP.match(name)
    assert m, name
    yymm = month or datetime.date.today().strftime("%y.%m")
    return f"snapshot_{m.group(1)}_{m.group(2)}_v{yymm}.{int(m.group(5)) + 1}.parquet"


RANK_NAMES = ["species", "genus", "family", "order", "class", "phylum", "kingdom"]
ALGO_CONF = "lepinet-tolv2-confident"


def _kappa_cut(order_npz, kim_npz, q=0.002):
    """t: the (1 - q) quantile of s on Kim's crops, out of fold with each site held out (journal 2026-11-30)."""
    o, k = np.load(order_npz, allow_pickle=False), np.load(kim_npz, allow_pickle=False)
    p, mass = o["oof_site"].astype(np.float64), k["mass"].astype(np.float64)
    ok = ~np.isnan(p).any(1)
    s = np.log(np.maximum(mass[ok, 16:].sum(1), 1e-12)) - np.log(np.maximum((p[ok] * mass[ok, :16]).max(1), 1e-30))
    return float(np.quantile(s, 1 - q))


def merge(a):
    """Each snapshot with three new rows per labelled detection, same schema, under its next version:
    - ALGO, taxonlevel "order": Kim Bjerge's 16 categories (his strings and ids) or Other (labelid 16). The joined order
      head (v2's embedding + the untrained ViT-L/16's features, `dev/123 build --raw`) times ToL over the 16; Other when
      s = log(ToL mass outside the 16) - log(max_c head(c) x ToL(c)) exceeds the cut t (kappa rule), or when the crop's
      max cosine to the clean egg-batch references reaches --egg-cut. Score: the label's share of the normalised product
      (Other: kappa x outside mass over the same sum; egg batch: the cosine).
    - ALGO, taxonlevel "species": ToL's top species and its probability.
    - ALGO_CONF, taxonlevel = the back-off rank: the finest taxon ToL answers at 95 % precision on its validation fold
      (dev/126); no row when no rank is confident.
    Names and labelid: the GBIF backbone match of ToL's taxon (dev/126 gbif), ToL's own name with an empty id when
    unmatched. Side table per snapshot; all in one zip."""
    import zipfile
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    out = Path(a.out); mdir = out / "merged"; mdir.mkdir(parents=True, exist_ok=True)
    oj = np.load(a.order, allow_pickle=False)
    assert "joined" in oj.files, "--order must be the joined head (dev/123 build --raw)"
    mu, sd, W, b = (oj[k].astype(np.float32) for k in ("mu", "sd", "W", "b"))
    t_cut = _kappa_cut(a.order, a.kim); kappa = float(np.exp(-t_cut))
    t_v2 = _kappa_cut(a.order_v2, a.kim); kappa_v2 = float(np.exp(-t_v2))   # fallback: crops the second pass missed
    eg = np.load(a.egg_refs, allow_pickle=False)
    refs = eg["emb"][~eg["mixed"]].astype(np.float32); refs /= np.linalg.norm(refs, axis=1, keepdims=True)
    names = pd.read_parquet(a.gbif)
    npos = pd.Series(np.arange(len(names), dtype=float), index=pd.MultiIndex.from_frame(names[["rank", "idx"]]))
    disp = pa.array(list(np.where(names.gbif_name.to_numpy() != "", names.gbif_name.to_numpy(), names.tol_name.to_numpy())) + [""],
                    pa.string())
    key = pa.array(list(names.gbif_key.astype(str).to_numpy()) + [""], pa.string())
    levels = pa.array(RANK_NAMES + ["none"], pa.string())
    kim_arr = pa.array(list(oc().KIM) + ["Other"], pa.string())   # Kim's strings in his id order (checked on mcc24 rows)
    nrm = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    retry = {p.name for p in Path(a.parts_retry).iterdir()} if a.parts_retry else set()
    report = []
    print(f"kappa cut t {t_cut:.3f} (kappa {kappa:.4f}); egg cut {a.egg_cut}", flush=True)
    for w in work_files(a.files, a.years):
        full = Path(a.parts_retry if w.stem in retry else a.parts) / w.stem
        chunks = sorted(full.glob("chunk_*.parquet"))
        if not chunks:
            continue
        side = []
        for f in chunks:
            if "labelid" not in pq.read_schema(f).names:      # every image of the chunk failed
                continue
            r = pq.read_table(f, columns=["detectionid", "status", "tol_mass_16", "tol_inside_16", "p_order_head_16"]).to_pandas()
            # Features memory-mapped and the head run in slices: a chunk holds up to 386 k crops (avjf_denmark_2025),
            # and its joined matrix alone would be 3.2 GB in float32. Every step is per crop; slicing changes only BLAS
            # rounding (on 19 snapshots: no label changed, scores within 2e-6, side-table values within 6.2e-6).
            E = np.load((Path(a.emb) / w.stem / f.name if a.emb else f).with_suffix(".emb.npy"), mmap_mode="r", allow_pickle=False)
            assert len(E) == len(r), f
            rf = Path(a.parts_raw) / w.stem / f.name
            oki = np.flatnonzero((r.status == "ok").to_numpy())
            if rf.exists() and rf.with_suffix(".raw.npy").exists():
                rr = pq.read_table(rf, columns=["detectionid"]).to_pandas()
                R = np.load(rf.with_suffix(".raw.npy"), mmap_mode="r", allow_pickle=False)
                ri_all = pd.Series(np.arange(len(rr)), index=rr.detectionid).reindex(r.detectionid.iloc[oki]).to_numpy()
            else:                                              # the second pass has no such chunk: fallback for all
                R, ri_all = None, np.full(len(oki), np.nan)
            for j in range(0, len(oki), 50_000):
                ix, ri = oki[j:j + 50_000], ri_all[j:j + 50_000]
                have = ~np.isnan(ri)
                if R is not None:
                    Rk = np.asarray(R[np.nan_to_num(ri).astype(np.int64)], np.float32)
                    have &= ~np.isnan(Rk).any(1)
                else:
                    Rk = np.ones((len(ix), mu.shape[0] - 1024), np.float32)
                e = np.asarray(E[ix], np.float32)
                X = np.concatenate([nrm(e), nrm(np.where(have[:, None], Rk, 1.0))], 1)
                lg = ((X - mu) / sd) @ W + b; lg -= lg.max(1, keepdims=True); pa_ = np.exp(lg); pa_ /= pa_.sum(1, keepdims=True)
                p_v2 = np.stack(r.p_order_head_16.iloc[ix].to_numpy()).astype(np.float64)   # v2's own head, from the run
                pa_ = np.where(have[:, None], pa_, p_v2)
                tc, kp = np.where(have, t_cut, t_v2), np.where(have, kappa, kappa_v2)
                m16 = np.stack(r.tol_mass_16.iloc[ix].to_numpy()).astype(np.float64)
                mout = np.clip(1 - r.tol_inside_16.iloc[ix].to_numpy().astype(np.float64), 0, 1)
                pm = pa_ * m16
                s = np.log(np.maximum(mout, 1e-12)) - np.log(np.maximum(pm.max(1), 1e-30))
                Z = pm.sum(1) + kp * mout
                lab = np.where(s > tc, 16, pm.argmax(1))
                score = np.where(lab == 16, kp * mout / Z, pm.max(1) / Z)
                reason = np.where(s > tc, "kappa", "")
                egg = (nrm(e) @ refs.T).max(1)
                is_egg = egg >= a.egg_cut
                lab, score, reason = np.where(is_egg, 16, lab), np.where(is_egg, egg, score), np.where(is_egg, "egg", reason)
                side.append(pd.DataFrame({"detectionid": r.detectionid.iloc[ix].to_numpy(), "order_labelid": lab,
                                          "order_score": score, "other_reason": reason, "kappa_s_minus_t": s - tc,
                                          "egg_cos": egg, "tol_inside_16": 1 - mout, "joined_head": have}))
            del E, R
        side = pd.concat(side, ignore_index=True)
        bo = pd.read_parquet(Path(a.backoff) / "rows" / f"{w.stem}.parquet")
        side = side.merge(bo, on="detectionid", how="left", validate="one_to_one")
        assert side.species_idx.notna().all(), f"{w.stem}: crops without back-off rows"
        # Names as positions into the GBIF table (`disp`: GBIF name, else ToL's; `key`: GBIF key or ""); position
        # len(disp) is the empty name of a detection without a confident rank. Strings stay in Arrow (compact), so
        # the largest snapshot (4.1 M detections, 33 M rows) fits in a few GB.
        sp_pos = npos.reindex(pd.MultiIndex.from_arrays([np.zeros(len(side), int), side.species_idx.astype(int)])).to_numpy()
        assert not np.isnan(sp_pos).any(), f"{w.stem}: species without a GBIF-table row"
        conf = side.conf_rank.to_numpy() < len(RANK_NAMES)
        cf_pos = npos.reindex(pd.MultiIndex.from_arrays([side.conf_rank.clip(upper=6).astype(int),
                                                         side.conf_idx.clip(lower=0).astype(int)])).to_numpy()
        assert not np.isnan(cf_pos[conf]).any(), f"{w.stem}: back-off taxa without a GBIF-table row"
        sp_pos = sp_pos.astype(np.int64); cf_pos = np.where(conf, np.nan_to_num(cf_pos), len(disp) - 1).astype(np.int64)
        lvl_pos = side.conf_rank.astype(int).clip(upper=len(RANK_NAMES)).to_numpy()
        # The third row, for every detection (owner, 2026-12-03): the back-off answer (abovethreshold true), else ToL's
        # top kingdom with its probability, below that kingdom's threshold (abovethreshold false).
        kd = len(RANK_NAMES) - 1
        kd_pos = npos.reindex(pd.MultiIndex.from_arrays([np.full(len(side), kd), side.top_kingdom_idx.astype(int)])).to_numpy()
        assert not np.isnan(kd_pos[~conf]).any(), f"{w.stem}: default kingdoms without a GBIF-table row"
        r3_pos = np.where(conf, cf_pos, np.nan_to_num(kd_pos)).astype(np.int64)
        r3_lvl = np.where(conf, lvl_pos, kd)
        r3_p = np.where(conf, side.conf_p.to_numpy(np.float64), side.top_kingdom_p.to_numpy(np.float64))
        snap = DATA / "detections" / f"{w.stem}.parquet"
        name = bumped(snap.name, a.month) if a.bump else snap.name
        st = pa.Table.from_pandas(side, preserve_index=False)
        for col, pos, arr in (("species_name", sp_pos, disp), ("species_key", sp_pos, key), ("conf_level", lvl_pos, levels),
                              ("conf_name", cf_pos, disp), ("conf_key", cf_pos, key)):
            st = st.append_column(col, arr.take(pa.array(pos)))
        pq.write_table(st, mdir / f"{Path(name).stem}.side.parquet")
        del st
        # The snapshot: its own rows copied batch by batch, then a second pass over its mcc24 rows (the first row of
        # each labelled detection) for the three new row sets, with every other column copied from that row.
        f = pq.ParquetFile(snap)
        schema = f.schema_arrow
        sidx = pd.Index(side.detectionid)
        assert sidx.is_unique, w.stem
        done = np.zeros(len(side), bool)
        n_new = 0
        with pq.ParquetWriter(mdir / name, schema, compression="zstd") as wr:
            for bt in f.iter_batches(batch_size=1_000_000):
                wr.write_batch(bt)
            for bt in f.iter_batches(batch_size=1_000_000):
                mb = bt.filter(pc.equal(bt["algorithm"], "mcc24"))
                ix = sidx.get_indexer(mb["detectionid"].to_numpy(zero_copy_only=False))
                keep = ix >= 0
                keep[keep] = ~done[ix[keep]]
                keep &= ~pd.Series(ix).duplicated().to_numpy()
                sel = np.flatnonzero(keep)
                if not len(sel):
                    continue
                pos = ix[sel]; done[pos] = True
                base = pa.Table.from_batches([mb]).take(pa.array(sel))
                n = len(sel)

                def rows(algorithm, level, label, labelid, score, above=None, base=base, n=n):
                    x = base
                    for col, v in (("algorithm", pa.array(np.full(n, algorithm), pa.string()) if isinstance(algorithm, str) else algorithm),
                                   ("taxonlevel", pa.array(np.full(n, level), pa.string()) if isinstance(level, str) else level),
                                   ("label", label), ("labelid", labelid),
                                   ("score", pa.array(np.asarray(score, float).round(6), pa.float64())),
                                   ("abovethreshold", pa.nulls(n, pa.bool_()) if above is None else pa.array(above, pa.bool_()))):
                        x = x.set_column(schema.get_field_index(col), schema.field(col), v)
                    return x

                ol = side.order_labelid.to_numpy()[pos]
                tabs = [rows(ALGO, "order", kim_arr.take(pa.array(ol)), pa.array(ol.astype(str)), side.order_score.to_numpy()[pos]),
                        rows(ALGO, "species", disp.take(pa.array(sp_pos[pos])), key.take(pa.array(sp_pos[pos])),
                             side.species_p.to_numpy()[pos])]
                tabs.append(rows(ALGO_CONF, levels.take(pa.array(r3_lvl[pos])), disp.take(pa.array(r3_pos[pos])),
                                 key.take(pa.array(r3_pos[pos])), r3_p[pos], above=conf[pos]))
                for x in tabs:
                    wr.write_table(x.cast(schema)); n_new += x.num_rows
        assert done.all(), f"{w.stem}: {int((~done).sum())} labelled detections without an mcc24 row"
        assert n_new == 3 * len(side), w.stem
        report.append({"file": snap.name, "written_as": name, "labelled": len(side), "other": int((side.order_labelid == 16).sum()),
                       "egg": int((side.other_reason == "egg").sum()), "joined_head": int(side.joined_head.sum()),
                       "confident_rows": int(conf.sum()), "default_rows": int((~conf).sum()), "new_rows": n_new,
                       "species_matched": float((key.take(pa.array(sp_pos)).to_numpy(zero_copy_only=False) != "").mean())})
        print(report[-1], flush=True)
        del side, sidx, done
    (mdir / "README.txt").write_text(README_MERGE.format(algo=ALGO, conf=ALGO_CONF, t=t_cut, egg=a.egg_cut))
    if a.thresholds:
        shutil.copyfile(a.thresholds, mdir / "tol_thresholds.parquet")
    zpath = out / (a.zip or "ami_detections_tolv2.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(mdir.iterdir()):
            z.write(f, f.name)
    pd.DataFrame(report).to_csv(out / "merge_report.csv", index=False)
    print("wrote", zpath)


README_MERGE = """ToL v2 (lepinet) rows added to the AMI detection snapshots, 2024-2025.

Each snapshot keeps every existing row and gains, per detection whose image could be read, three rows; the other
columns are copied from the detection's mcc24 row. abovethreshold is empty in rows 1 and 2 and set in row 3.

1. algorithm '{algo}', taxonlevel 'order': label = one of Kim Bjerge's 16 categories (his strings and ids, as in the
   mcc24 rows) or 'Other' (labelid 16). A linear head fitted on Kim's labelled crops over ToL v2's embedding joined with
   an untrained DINOv3 ViT-L/16's features, multiplied category by category with ToL's own probability for each
   category. Other when ToL's probability outside the 16 outweighs the best category by more than a fixed factor
   (log ratio above {t:.3f}, set so that 0.2 % of Kim's crops would be sent to Other), or when the crop resembles
   the reference egg batches (cosine {egg} or more). score = the label's share of the combined probability (egg
   batches: the cosine).
2. algorithm '{algo}', taxonlevel 'species': ToL v2's top species and its probability (one softmax over 190,199
   species, no regional list).
3. algorithm '{conf}', taxonlevel = species, genus, family, order, class, phylum or kingdom: the finest taxon ToL v2
   names with 95 % precision on its own validation images (thresholds per taxon, rank by rank). score = ToL's
   probability for that taxon; abovethreshold true. When ToL is that sure at no rank: taxonlevel 'kingdom', ToL's
   top kingdom and its probability, below that kingdom's threshold; abovethreshold false. Measured on the rows with
   abovethreshold true: on ToL's test images 95 % correct (75 % of images answered at species); on labelled moth-trap
   crops (47,905, Flemming's dataset) 88 % correct, 85 % at species (64 % answered there). Unmeasured on non-moth
   trap crops.

Names and labelid in rows 2 and 3: the GBIF backbone match of ToL's taxon name (name with authorship, GBIF usage key;
a synonym's accepted name and key); ToL's own name with an empty labelid when there is no exact or fuzzy match.

<name>.side.parquet: per detection, the order label and score, the reason for Other (kappa, egg), the log ratio minus
the cut, the egg-batch cosine, ToL's mass inside the 16, whether the joined head was used (a crop whose image failed
in the second pass falls back to the head on ToL v2's embedding alone, with its own cut), the species and back-off
answers with ToL's indices and GBIF keys (conf_level 'none': no rank confident), ToL's top kingdom and its
probability.

tol_thresholds.parquet: the back-off threshold of every taxon in ToL v2's head (237,563: 190,199 species up to 7
kingdoms). A crop is answered at the first rank, species to kingdom, where ToL's top taxon at that rank has a
probability at or above its threshold. Columns: rank, rank_idx (0 species ... 6 kingdom), idx (ToL's index at that
rank, as species_idx and conf_idx in the side tables), lineage (ToL's names, kingdom|phylum|...), threshold (inf: never
answered), source ('own': the top taxon of at least 30 validation images that reached this rank, its threshold the
lowest at which those images are at least 95 % correct; 'pooled': the rank's shared threshold, the same rule over all
its rarer taxa together), n_val (validation images that reached this rank with this taxon on top), val_answered and
val_correct (of those, answered here and right), gbif_name and gbif_key (only for the taxa that appear in these rows;
empty otherwise).

Crops whose image could not be downloaded (HTTP 404 on ERDA) have no new rows.
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["fetch", "plan", "sample", "run", "merge"])
    p.add_argument("--years", help="comma list, e.g. 2024,2025 (default: all)")
    p.add_argument("--files", help="comma list of snapshot stems (default: every work file)")
    p.add_argument("--images", type=int, default=300, help="sample: images to draw")
    p.add_argument("--release", type=Path)
    p.add_argument("--order", type=Path)
    p.add_argument("--out")
    p.add_argument("--zip")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=max(2, effective_cpus() - 4))
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--crop-queue", type=int, default=64, help="images held decoded, waiting for the GPU")
    p.add_argument("--chunk-images", type=int, default=2000)
    p.add_argument("--limit-images", type=int)
    p.add_argument("--kim-ref", help="run: Kim's crops embedded by `dev/123 embed-kim` (adds kim_max_cos, kim_nn_label)")
    p.add_argument("--kim-index", help="run: dev/115's index.csv, Kim's labels in the order of --kim-ref")
    p.add_argument("--save-emb", action="store_true", help="run: keep each crop's embedding (float16) beside its part")
    p.add_argument("--raw-weights", type=Path, help="run: timm weights of an untrained trunk; its features (float16) are "
                   "kept beside each part as .raw.npy (dev/125's read), for the joined order head")
    p.add_argument("--raw-model", default="vit_large_patch16_dinov3.lvd1689m", help="run: timm name for --raw-weights")
    p.add_argument("--bump", action="store_true", help="merge: write each snapshot under its next version number")
    p.add_argument("--month", help="merge --bump: the version's YY.MM (default: this month)")
    p.add_argument("--parts", help="merge: the full run's parts (ToL outputs, .emb.npy)")
    p.add_argument("--parts-retry", help="merge: the re-run snapshots' parts, used in place of --parts")
    p.add_argument("--parts-raw", help="merge: the second pass's parts (.raw.npy, the untrained trunk's features)")
    p.add_argument("--emb", help="merge: folder of <snapshot>/chunk_*.emb.npy when they are not beside the parts")
    p.add_argument("--kim", help="merge: Kim's crops through the release (dev/123 embed-kim), for the kappa cut")
    p.add_argument("--order-v2", help="merge: v2's own order head (the full run's), the fallback for crops without raw features")
    p.add_argument("--egg-refs", help="merge: the egg-batch reference embeddings (egg_refs.npz)")
    p.add_argument("--egg-cut", type=float, default=0.70, help="merge: max cosine to the egg references for Other")
    p.add_argument("--backoff", help="merge: dev/126 apply's folder (rows/<snapshot>.parquet)")
    p.add_argument("--gbif", help="merge: dev/126 gbif's names parquet")
    p.add_argument("--thresholds", help="merge: dev/126 thresholds' table, copied into the zip as tol_thresholds.parquet")
    a = p.parse_args()
    {"fetch": fetch, "plan": plan, "sample": sample, "run": run, "merge": merge}[a.step](a)


if __name__ == "__main__":
    main()
