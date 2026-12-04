"""ToL v2 back-off (owner, 2026-12-02): per image, the finest rank whose top taxon ToL is confident about, calibrated per
taxon on tol256's validation fold, scored on its test fold, then applied to the AMI ERDA crops (with the species row).

Per-rank probabilities: one species softmax summed up the taxonomy, from the L2-normalised 1024-d embedding (the release's
`predict.score` after its hidden layer; mini_trainer's `plans/backoff/backoff_probs.py`, ported here in torch, float32
with TF32 off, so validation, test and AMI rows come from the same arithmetic). Ranks run 0 = species ... 6 = kingdom.

Policy: for r = 0, 1, ..., 6 let t_r be the top taxon at rank r and p_r its probability; answer (r, t_r) at the first r
with p_r >= theta[r, t_r].
- theta[r, t]: when t is the top taxon of at least MIN_N validation images at rank r, the lowest threshold at which those
  images with p_r at or above it are at least TARGET correct (their true rank-r taxon is t); none reaches it: never.
- Taxa with fewer than MIN_N such images share theta_r: the same rule pooled over all of them at rank r.
- An image whose true taxon is not in the head (label index -1) counts as wrong wherever it is answered.

    python -I dev/126_tol_backoff.py probs --release R --src DIR --out F.parquet [--device cuda]       # mt's val or test
    python -I dev/126_tol_backoff.py probs-ami --release R --parts DIR [--retry DIR] --out DIR [--device cuda]
    python -I dev/126_tol_backoff.py calibrate --val VAL.parquet --out THETA.npz [--target 0.95] [--min-n 30]
    python -I dev/126_tol_backoff.py evaluate --test TEST.parquet --theta THETA.npz
    python -I dev/126_tol_backoff.py apply --release R --probs DIR --theta THETA.npz --out DIR      # AMI answers, taxa
    python -I dev/126_tol_backoff.py gbif --taxa DIR/taxa.parquet --out NAMES.parquet [--threads 4]
    python -I dev/126_tol_backoff.py thresholds --release R --val VAL.parquet --theta THETA.npz --gbif NAMES.parquet --out T.parquet
    python -I dev/126_tol_backoff.py trap-logits --release R --src EMB_DIR --map map_species.csv --out LOGITS_DIR   # dev/107

`probs` reads mt's dump (`rows/part-*.parquet`: row, key, label_idx_0..6; `embeddings/part-*.parquet`: row, e0..e1023)
and writes, per image, the top K taxa and probabilities at each rank plus the true indices. `probs-ami` reads dev/124's
parts (`chunk_*.parquet` with status, `chunk_*.emb.npy` row-aligned) and writes one file per snapshot series.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path

import numpy as np

K = 3            # taxa kept per rank and image
RANKS = 7


# ------------------------------------------------------------------------------------------------ probabilities
def load_head(release):
    """The release's default head (its own predict.py), as numpy arrays plus names per rank."""
    import importlib.util
    import sys
    release = Path(release)
    spec = importlib.util.spec_from_file_location("release_predict", release / "predict.py")
    s = importlib.util.module_from_spec(spec); sys.modules["release_predict"] = s; spec.loader.exec_module(s)
    cfg = json.loads((release / "config.json").read_text())
    h = cfg["heads"][cfg["default_head"]]
    return s.load_head(release / h["file"], release / h["labels"])


class TorchHead:
    def __init__(self, head, device):
        import torch
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.direction, self.magnitude, self.bias = f(head.direction), f(head.magnitude), f(head.bias)
        self.parents = [torch.as_tensor(np.asarray(p), dtype=torch.int64, device=device) for p in head.parents]
        self.sizes, self.after = list(head.sizes), bool(head.magnitude_after_angle)
        self.dim = head.direction.shape[1]


def rank_log_probs(e, th):
    """backoff_probs.rank_log_probs_torch: zscore of the cosine, logsumexp up the tree, log_softmax per rank."""
    import torch
    cos = e @ th.direction.T
    z = lambda c: (torch.acos(-c.clamp(-1 + 1e-7, 1 - 1e-7)) - math.pi / 2) / (1 / (th.dim - 2) ** 0.5)
    logits = z(cos) * th.magnitude + th.bias if th.after else z(cos * th.magnitude) + th.bias
    ranks = [logits]
    for parent, size in zip(th.parents, th.sizes[1:]):
        x = ranks[-1]; idx = parent.expand_as(x)
        peak = torch.full((len(x), size), -math.inf, device=x.device).scatter_reduce(1, idx, x, reduce="amax", include_self=True)
        tot = torch.zeros_like(peak).scatter_add(1, idx, (x - peak.gather(1, idx)).exp())
        ranks.append(tot.log() + peak)
    return [r.log_softmax(-1) for r in ranks]


def _setup(device):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return torch, torch.device(device)


def topk_ranks(E, th, torch, dev, batch=1024):
    """E [N, 1024] float -> {f"i{k}_{r}": int32, f"p{k}_{r}": float32} for the top K taxa at each rank."""
    out = {f"{c}{k}_{r}": [] for r in range(RANKS) for k in range(K) for c in "ip"}
    with torch.inference_mode():
        for s in range(0, len(E), batch):
            e = torch.as_tensor(np.asarray(E[s:s + batch], np.float32), device=dev)
            for r, lp in enumerate(rank_log_probs(e, th)):
                v, i = lp.topk(K, dim=1)
                v, i = v.exp().cpu().numpy(), i.cpu().numpy().astype(np.int32)
                for k in range(K):
                    out[f"i{k}_{r}"].append(i[:, k]); out[f"p{k}_{r}"].append(v[:, k])
    return {k: np.concatenate(v) for k, v in out.items()}


def probs(a):
    import pandas as pd
    import pyarrow.parquet as pq
    torch, dev = _setup(a.device)
    th = TorchHead(load_head(a.release), dev)
    src = Path(a.src); frames, t0 = [], time.time()
    for f in sorted(glob.glob(str(src / "rows" / "part-*.parquet"))):
        rows = pq.read_table(f, columns=["row", "key"] + [f"label_idx_{r}" for r in range(RANKS)]).to_pandas()
        emb = pq.read_table(src / "embeddings" / Path(f).name).to_pandas()
        assert (emb["row"].to_numpy() == rows["row"].to_numpy()).all(), f
        E = emb[[f"e{j}" for j in range(1024)]].to_numpy(np.float32)
        if a.limit:
            rows, E = rows.iloc[:a.limit], E[:a.limit]
        frames.append(pd.concat([rows.reset_index(drop=True), pd.DataFrame(topk_ranks(E, th, torch, dev, a.batch))], axis=1))
        if a.limit:
            break
        print(f"{Path(f).name}: {sum(map(len, frames)):,} rows ({time.time() - t0:.0f} s)", flush=True)
    pd.concat(frames, ignore_index=True).to_parquet(a.out, index=False)
    print("wrote", a.out)


def probs_ami(a):
    import pandas as pd
    import pyarrow.parquet as pq
    torch, dev = _setup(a.device)
    th = TorchHead(load_head(a.release), dev)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    retry = {p.name for p in Path(a.retry).iterdir()} if a.retry else set()
    t0, n = time.time(), 0
    for sd in sorted(Path(a.parts).iterdir()):
        if (out / f"{sd.name}.parquet").exists():
            continue
        src = Path(a.retry) / sd.name if sd.name in retry else sd
        frames = []
        for f in sorted(src.glob("chunk_*.parquet")):
            st = pq.read_table(f, columns=["detectionid", "status"]).to_pandas()
            E = np.load(f.with_suffix(".emb.npy"), allow_pickle=False)
            assert len(E) == len(st), f
            ok = (st.status == "ok").to_numpy()
            if not ok.any():
                continue
            frames.append(pd.concat([st[ok].reset_index(drop=True)[["detectionid"]],
                                     pd.DataFrame(topk_ranks(E[ok], th, torch, dev, a.batch))], axis=1))
        if frames:
            d = pd.concat(frames, ignore_index=True); d.to_parquet(out / f"{sd.name}.parquet", index=False); n += len(d)
        print(f"{sd.name}: {n:,} crops ({time.time() - t0:.0f} s)", flush=True)


# ------------------------------------------------------------------------------------------------ policy
def _theta_from(p, ok, target):
    """Lowest threshold whose top-p set is at least `target` correct (p sorted descending inside); inf if none."""
    o = np.argsort(-p, kind="stable")
    prec = np.cumsum(ok[o]) / np.arange(1, len(o) + 1)
    good = np.nonzero(prec >= target)[0]
    return float(p[o][good[-1]]) if len(good) else math.inf


def _calibrate(v, target, min_n):
    """Rank by rank, finest first, each rank on the images not answered at a finer one (the policy's own order), so
    each rank's answers are calibrated on the images that actually reach it."""
    out, pooled, todo = {}, [], np.ones(len(v), bool)
    for r in range(RANKS):
        t_all, p_all = v[f"i0_{r}"].to_numpy(), v[f"p0_{r}"].to_numpy()
        lab = v[f"label_idx_{r}"].to_numpy()
        size = int(max(t_all.max(), lab.max()) + 1)
        t, p, ok = t_all[todo], p_all[todo], (t_all == lab)[todo]
        th = np.full(size, np.nan)
        cnt = np.bincount(t, minlength=size)
        order = np.argsort(t, kind="stable"); bounds = np.searchsorted(t[order], np.arange(size + 1))
        for c in np.nonzero(cnt >= min_n)[0]:
            sl = order[bounds[c]:bounds[c + 1]]
            th[c] = _theta_from(p[sl], ok[sl], target)
        few = cnt[t] < min_n
        th_r = _theta_from(p[few], ok[few], target) if few.any() else math.inf
        th[np.isnan(th)] = th_r
        out[f"theta_{r}"] = th; pooled.append(th_r)
        own = cnt >= min_n
        hit = todo & (p_all >= th[t_all])
        # per taxon: validation images that reach rank r with it on top, and of those answered here, how many right
        out[f"n_{r}"] = cnt
        out[f"answered_{r}"] = np.bincount(t_all[hit], minlength=size)
        out[f"correct_{r}"] = np.bincount(t_all[hit & (t_all == lab)], minlength=size)
        print(f"rank {r}: {int(todo.sum()):,} images reach it; {int(own.sum()):,} taxa with their own threshold (median "
              f"{np.median(th[own]) if own.any() else float('nan'):.4f}, never confident {int(np.isinf(th[own]).sum()):,}); "
              f"pooled {th_r:.4f}; answered here {int(hit.sum()):,}, correct {np.mean((t_all == lab)[hit]) if hit.any() else float('nan'):.4f}",
              flush=True)
        todo &= ~hit
    out["pooled"] = np.array(pooled)
    return out


def calibrate(a):
    import pandas as pd
    v = pd.read_parquet(a.val)
    print("per taxon:")
    per_taxon = _calibrate(v, a.target, a.min_n)
    print("per rank only (every taxon on its rank's pooled threshold):")
    per_rank = _calibrate(v, a.target, 10 ** 12)
    keep = lambda d: {k: x for k, x in d.items() if k.startswith(("theta_", "pooled"))}
    np.savez(a.out, **keep(per_taxon), **{f"rank_{k}": x for k, x in keep(per_rank).items()}, target=a.target, min_n=a.min_n)
    print("wrote", a.out)


def trap_logits(a):
    """ToL v2's species logits for Flemming's trap crops (owner, 2026-12-03), from mt's stored embeddings (e-tol-emb:
    crops.json, keys.json, <view>.emb.npy), as a dev/107 logits folder: one column per key of keys.json (the lepinet
    keys ToL has a class for, each on its canonical ToL class: map_species.csv, most training images per class), float32,
    the release head's arithmetic (rank_log_probs before the softmax)."""
    import pandas as pd
    torch, dev = _setup(a.device)
    th = TorchHead(load_head(a.release), dev)
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = json.loads((src / "keys.json").read_text())
    m = pd.read_csv(a.map, dtype={"speciesKey": str, "tol_class": str})
    m = m[m["tol_class"].notna()].sort_values("n_train", ascending=False, kind="stable").drop_duplicates("tol_class")
    col = dict(zip(m["speciesKey"], m["tol_index"].astype(int)))
    idx = torch.as_tensor([col[k] for k in keys], device=dev)
    assert len(set(idx.tolist())) == len(keys), "two keys on one ToL class"
    z = lambda c: (torch.acos(-c.clamp(-1 + 1e-7, 1 - 1e-7)) - math.pi / 2) / (1 / (th.dim - 2) ** 0.5)
    views = [p.name[:-len(".emb.npy")] for p in sorted(src.glob("*.emb.npy"))]
    for v in views:
        E = np.load(src / f"{v}.emb.npy", mmap_mode="r")
        L = np.lib.format.open_memmap(out / f"{v}.npy", mode="w+", dtype=np.float32, shape=(len(E), len(keys)))
        with torch.inference_mode():
            for s in range(0, len(E), a.batch):
                e = torch.as_tensor(np.asarray(E[s:s + a.batch], np.float32), device=dev)
                cos = e @ th.direction[idx].T
                lg = z(cos) * th.magnitude[idx] + th.bias[idx] if th.after else z(cos * th.magnitude[idx]) + th.bias[idx]
                L[s:s + a.batch] = lg.cpu().numpy()
        L.flush(); del L
        print(f"{v}: {len(E):,} crops x {len(keys):,} keys", flush=True)
    for f in ("crops.json", "keys.json"):
        (out / f).write_text((src / f).read_text())
    (out / "meta.json").write_text(json.dumps({"model": "ToL v2 release_final", "release": str(a.release), "views": views,
                                               "source": str(src), "columns": "keys.json, canonical ToL class"}))


def thresholds(a):
    """Every ToL taxon's back-off threshold as one table (owner, 2026-12-03), recalibrated from the validation rows and
    checked equal to THETA.npz, with ToL's lineage, the GBIF name and key where `gbif` matched one, and the validation
    counts behind it."""
    import pandas as pd
    theta = dict(np.load(a.theta))
    cols = [f"{k}_{r}" for r in range(RANKS) for k in ("i0", "p0", "label_idx")]
    v = pd.read_parquet(a.val, columns=cols)
    c = _calibrate(v, float(theta["target"]), int(theta["min_n"]))
    cfg = json.loads((Path(a.release) / "config.json").read_text())
    labels = json.loads((Path(a.release) / cfg["heads"][cfg["default_head"]]["labels"]).read_text())["labels"]
    names = pd.read_parquet(a.gbif)[["rank", "idx", "gbif_name", "gbif_key"]]
    out = []
    for r in range(RANKS):
        th = theta[f"theta_{r}"]
        assert len(th) == len(labels[r]) and np.array_equal(c[f"theta_{r}"], th), f"rank {r}: THETA.npz is not this calibration"
        pad = lambda x: np.pad(x, (0, len(th) - len(x)))
        n = pad(c[f"n_{r}"])
        assert np.all(th[n < int(theta["min_n"])] == theta["pooled"][r])
        out.append(pd.DataFrame({"rank": RANK_NAMES[r], "rank_idx": np.int8(r), "idx": np.arange(len(th), dtype=np.int32),
                                 "lineage": labels[r], "threshold": th,
                                 "source": np.where(n >= int(theta["min_n"]), "own", "pooled"),
                                 "n_val": n, "val_answered": pad(c[f"answered_{r}"]), "val_correct": pad(c[f"correct_{r}"])}))
    t = pd.concat(out, ignore_index=True)
    t = t.merge(names.rename(columns={"rank": "rank_idx"}).astype({"rank_idx": np.int8, "idx": np.int32}),
                on=["rank_idx", "idx"], how="left", validate="one_to_one")
    t[["gbif_name", "gbif_key"]] = t[["gbif_name", "gbif_key"]].fillna("")
    t.to_parquet(a.out, index=False)
    print(t.groupby("rank", sort=False).apply(lambda g: f"{len(g):,} taxa, {(g.source == 'own').sum():,} own, "
                                              f"{np.isinf(g.threshold).sum():,} never, {(g.gbif_key != '').sum():,} GBIF").to_string())
    print("wrote", a.out)


def backoff(d, theta):
    """-> (rank, taxon index, probability) per row; rank 7 = no rank confident."""
    n = len(d)
    rank, tax, prob = np.full(n, RANKS, np.int8), np.full(n, -1, np.int64), np.zeros(n, np.float32)
    todo = np.ones(n, bool)
    for r in range(RANKS):
        t, p = d[f"i0_{r}"].to_numpy(), d[f"p0_{r}"].to_numpy()
        th = theta[f"theta_{r}"]
        thr = np.where(t < len(th), th[np.minimum(t, len(th) - 1)], theta["pooled"][r])   # unseen in val: pooled
        hit = todo & (p >= thr)
        rank[hit], tax[hit], prob[hit] = r, t[hit], p[hit]
        todo &= ~hit
    return rank, tax, prob


def evaluate(a):
    import pandas as pd
    d = pd.read_parquet(a.test)
    theta = dict(np.load(a.theta))
    names = ["species", "genus", "family", "order", "class", "phylum", "kingdom", "none"]
    res = {}
    per_rank = {k[len("rank_"):]: v for k, v in theta.items() if k.startswith("rank_")}
    for label, th in (("per taxon", theta), ("per rank only", per_rank)):
        rank, tax, prob = backoff(d, th)
        ok = np.zeros(len(d), bool)
        for r in range(RANKS):
            m = rank == r
            ok[m] = tax[m] == d[f"label_idx_{r}"].to_numpy()[m]
        rows = []
        for r in range(RANKS + 1):
            m = rank == r
            rows.append({"answered at": names[r], "share": m.mean(), "correct": ok[m].mean() if m.any() else np.nan})
        t = pd.DataFrame(rows)
        print(f"\n{label}: answered {np.mean(rank < RANKS):.4f}, correct where answered {ok[rank < RANKS].mean():.4f}, "
              f"mean rank {rank[rank < RANKS].mean():.3f}")
        print(t.round(4).to_string(index=False))
        res[label] = t
    for r in range(RANKS):     # plain top-1 at each rank, the reference
        print(f"top-1 at {names[r]}: {np.mean(d[f'i0_{r}'].to_numpy() == d[f'label_idx_{r}'].to_numpy()):.4f}")


def apply(a):
    """AMI rows: per crop the species answer (top 1) and the back-off answer; plus every taxon answered, for `gbif`."""
    import pandas as pd
    theta = dict(np.load(a.theta))
    head = load_head(a.release)
    out = Path(a.out); (out / "rows").mkdir(parents=True, exist_ok=True)
    seen = set()
    for f in sorted(Path(a.probs).glob("snapshot_*.parquet")):
        d = pd.read_parquet(f, columns=["detectionid"] + [f"{k}0_{r}" for r in range(RANKS) for k in ("i", "p")])
        rank, tax, prob = backoff(d, theta)
        # top kingdom: dev/124's default third row (below threshold) for a crop confident at no rank (owner, 2026-12-03)
        r = pd.DataFrame({"detectionid": d.detectionid, "species_idx": d["i0_0"].astype(np.int32), "species_p": d["p0_0"],
                          "conf_rank": rank, "conf_idx": tax.astype(np.int32), "conf_p": prob,
                          "top_kingdom_idx": d[f"i0_{RANKS - 1}"].astype(np.int32), "top_kingdom_p": d[f"p0_{RANKS - 1}"]})
        r.to_parquet(out / "rows" / f.name, index=False)
        seen |= {(0, int(i)) for i in np.unique(r.species_idx)}
        seen |= {(int(k), int(i)) for k, i in set(zip(rank[rank < RANKS].tolist(), tax[rank < RANKS].tolist()))}
        seen |= {(RANKS - 1, int(i)) for i in np.unique(r.top_kingdom_idx[rank == RANKS])}
        print(f"{f.stem}: {len(r):,} crops; answered at species {np.mean(rank == 0):.3f}, none {np.mean(rank == RANKS):.4f}", flush=True)
    t = pd.DataFrame(sorted(seen), columns=["rank", "idx"])
    t["lineage"] = [head.labels[k][i] for k, i in zip(t["rank"], t["idx"])]
    t.to_parquet(out / "taxa.parquet", index=False)
    print(f"{len(t):,} distinct taxa answered ->", out / "taxa.parquet")


RANK_NAMES = ["species", "genus", "family", "order", "class", "phylum", "kingdom"]


def gbif(a):
    """Match every answered ToL taxon to the GBIF backbone (public species/match; taxon names only, no token): its name
    with authorship and usage key, the accepted one for a synonym. Unmatched (no exact or fuzzy match at the same rank,
    confidence under 90) keep ToL's own name and an empty key. Cached: rows already matched are kept."""
    import pandas as pd
    import requests
    from concurrent.futures import ThreadPoolExecutor
    t = pd.read_parquet(a.taxa)
    out = Path(a.out)
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["rank", "idx"])
    todo = t.merge(done[["rank", "idx"]], how="left", indicator=True).query("_merge == 'left_only'").drop(columns="_merge")
    sess = requests.Session(); sess.headers["User-Agent"] = "lepinet-research-client"

    def get(url, params=None):
        for attempt in range(5):
            try:
                r = sess.get(url, params=params, timeout=30)
                if r.status_code == 200:
                    return r.json()
            except requests.RequestException:
                pass
            time.sleep(2 ** attempt)
        return None

    def one(row):
        parts = [x.replace("_", " ") for x in row.lineage.split("|")]
        name, rk = parts[-1], RANK_NAMES[row.rank]
        q = {"name": name, "rank": rk.upper(), "strict": "false", "verbose": "false"}
        for lvl, v in zip(["kingdom", "phylum", "class", "order", "family", "genus"], parts[:-1]):
            q[lvl] = v
        m = get("https://api.gbif.org/v1/species/match", q) or {}
        ok = m.get("matchType") in ("EXACT", "FUZZY") and m.get("rank", "").lower() == rk and m.get("confidence", 0) >= 90
        key, sci, status = (m.get("usageKey"), m.get("scientificName"), m.get("status")) if ok else (None, None, None)
        if ok and status == "SYNONYM" and m.get("acceptedUsageKey"):
            acc = get(f"https://api.gbif.org/v1/species/{m['acceptedUsageKey']}") or {}
            if acc.get("scientificName"):
                key, sci = acc.get("key", m["acceptedUsageKey"]), acc["scientificName"]
        return {"rank": row.rank, "idx": row.idx, "tol_name": name, "gbif_key": "" if key is None else str(key),
                "gbif_name": sci or "", "match": m.get("matchType", "ERROR"), "status": status or "",
                "confidence": m.get("confidence", -1)}

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(a.threads) as pool:
        for i, r in enumerate(pool.map(one, todo.itertuples())):
            rows.append(r)
            if (i + 1) % 2000 == 0:
                print(f"{i + 1:,}/{len(todo):,} ({time.time() - t0:.0f} s)", flush=True)
                pd.concat([done, pd.DataFrame(rows)]).to_parquet(out, index=False)
    res = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    res.to_parquet(out, index=False)
    print(res.groupby("rank").apply(lambda g: f"{(g.gbif_key != '').mean():.3f} matched of {len(g):,}").to_string())


def _implied(rank, tax, parents, R):
    """The policy's answer at rank R: the ancestor at R of an answer at rank <= R; -1 for an answer coarser than R or none."""
    a = tax.copy()
    for r in range(R):
        mv = rank <= r                      # rows sitting at rank r after the moves so far
        a[mv] = np.asarray(parents[r])[a[mv]]
    return np.where(rank <= R, a, -1)


def _cov_scores(pred, true):
    """pred (-1 = no answer), true at one rank -> coverage, precision where answered, labelled macro-F1 (a missed image
    is a false negative of its true taxon, never a false positive), accuracy over all images."""
    ok = pred == true
    size = int(max(pred.max(), true.max()) + 1)
    tp = np.bincount(true[ok], minlength=size)
    fp = np.bincount(pred[(pred >= 0) & ~ok], minlength=size)
    fn = np.bincount(true[~ok], minlength=size)
    sup = np.bincount(true, minlength=size) > 0
    f1 = 2 * tp[sup] / (2 * tp[sup] + fp[sup] + fn[sup])
    ans = pred >= 0
    return {"coverage": ans.mean(), "precision": ok[ans].mean() if ans.any() else np.nan, "macro_f1": f1.mean(),
            "accuracy_all": ok.mean(), "taxa": int(sup.sum())}


def coverage(a):
    """Coverage and macro-F1 of the back-off policy at each rank, for every THETA (comma list), against plain top-1, on
    the tol256 test fold (--test) and on Flemming's crops (--emb, mt's r0 embeddings; truth from --flem-script, mt's
    eval/tol/flem_backoff.py, imported unchanged) (owner, 2026-12-03)."""
    import importlib.util
    import sys
    import pandas as pd
    head = load_head(a.release)
    thetas = {Path(f).stem: dict(np.load(f)) for f in a.theta.split(",")}
    rows = []

    def score(name, sets, d, true, finest):
        for label, theta in thetas.items():
            rank, tax, _ = backoff(d, theta)
            for R in range(RANKS):
                imp = _implied(rank, tax, head.parents, R)
                for sname, m in sets.items():
                    v = m & (finest <= R)
                    rows.append({"data": name, "set": sname, "policy": f"{label} (target {float(theta['target']):.2f})",
                                 "rank": RANK_NAMES[R], "images": int(v.sum()), **_cov_scores(imp[v], true[v, R])})
        for R in range(RANKS):
            top = d[f"i0_{R}"].to_numpy().astype(np.int64)
            for sname, m in sets.items():
                v = m & (finest <= R)
                rows.append({"data": name, "set": sname, "policy": "plain top-1", "rank": RANK_NAMES[R],
                             "images": int(v.sum()), **_cov_scores(top[v], true[v, R])})

    if a.test:
        d = pd.read_parquet(a.test, columns=[f"{k}_{r}" for r in range(RANKS) for k in ("i0", "p0", "label_idx")])
        true = np.stack([d[f"label_idx_{r}"].to_numpy().astype(np.int64) for r in range(RANKS)], 1)
        assert (true >= 0).all(), "test rows with a missing rank"
        score("tol256 test", {"all": np.ones(len(d), bool)}, d, true, np.zeros(len(d), np.int64))
        del d, true
    if a.emb:
        spec = importlib.util.spec_from_file_location("flem_backoff", a.flem_script)
        fb = importlib.util.module_from_spec(spec); sys.modules["flem_backoff"] = fb; spec.loader.exec_module(fb)
        torch, dev = _setup(a.device)
        torch.set_num_threads(4)
        emb = Path(a.emb)
        crops = json.loads((emb / "crops.json").read_text())
        true, finest = fb.truth(head, crops)
        d = pd.DataFrame(topk_ranks(np.load(emb / "r0.emb.npy").astype(np.float32), TorchHead(head, dev), torch, dev, a.batch))
        S = Path(a.splits)
        sets = {"all": np.ones(len(crops), bool)}
        for sname, f in (("probe", "flemming_probe"), ("probe-ho", "flemming_probe_heldout_species")):
            sets[sname] = np.isin(crops, pd.read_parquet(S / f"{f}.parquet").image_path.to_numpy())
        # reproduction check against mt's flem-backoff.csv (95 %, all crops): answered share and lenient precision
        for label, theta in thetas.items():
            rank, tax, _ = backoff(d, theta)
            at = np.maximum(rank, finest)
            ok = np.zeros(len(crops), bool)
            for R in range(RANKS):
                m = (at == R) & (rank < RANKS)
                ok[m] = _implied(rank, tax, head.parents, R)[m] == true[m, R]
            print(f"Flemming {label}: answered {np.mean(rank < RANKS):.4f}, lenient precision {ok[rank < RANKS].mean():.4f}", flush=True)
        score("Flemming", sets, d, true, np.asarray(finest))
    t = pd.DataFrame(rows)
    t.to_csv(a.out, index=False)
    pd.set_option("display.width", 220)
    print(t.round(4).to_string(index=False))
    print("wrote", a.out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["probs", "probs-ami", "calibrate", "evaluate", "apply", "gbif", "thresholds", "trap-logits",
                                    "coverage"])
    p.add_argument("--emb", help="coverage: mt's Flemming embedding folder (crops.json, r0.emb.npy)")
    p.add_argument("--flem-script", help="coverage: mt's eval/tol/flem_backoff.py (its truth())")
    p.add_argument("--splits", default="/home/au761367/codes/lepinet/data/flemming/splits")
    p.add_argument("--release"); p.add_argument("--src"); p.add_argument("--parts"); p.add_argument("--retry")
    p.add_argument("--out"); p.add_argument("--val"); p.add_argument("--test"); p.add_argument("--theta")
    p.add_argument("--probs", help="apply: probs-ami's folder"); p.add_argument("--taxa", help="gbif: apply's taxa.parquet")
    p.add_argument("--gbif", help="thresholds: gbif's NAMES.parquet")
    p.add_argument("--map", help="trap-logits: mt's map_species.csv (lepinet key -> ToL class)")
    p.add_argument("--threads", type=int, default=4, help="gbif: concurrent requests")
    p.add_argument("--device", default="cpu")
    p.add_argument("--target", type=float, default=0.95)
    p.add_argument("--min-n", type=int, default=30)
    p.add_argument("--batch", type=int, default=1024, help="rows per GPU/CPU batch (species logits: batch x 190,199 floats)")
    p.add_argument("--limit", type=int, default=0, help="probs: first N rows of the first part only (smoke test)")
    a = p.parse_args()
    {"probs": probs, "probs-ami": probs_ami, "calibrate": calibrate, "evaluate": evaluate, "apply": apply,
     "gbif": gbif, "thresholds": thresholds, "trap-logits": trap_logits, "coverage": coverage}[a.step](a)


if __name__ == "__main__":
    main()
