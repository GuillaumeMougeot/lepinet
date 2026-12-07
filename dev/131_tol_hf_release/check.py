"""Checks for the Hugging Face release of ToL v2 (owner, 2026-12-04): specialise.py against the code behind our numbers.

    .venv/bin/python -I dev/131_tol_hf_release/check.py thresholds --out STAGE   # write backoff/thresholds_{95,99}.npz
    .venv/bin/python -I dev/131_tol_hf_release/check.py all [--release R]        # every check below, CPU, 4 threads

- views: TTA3 equals dev/117's tta3bm views (a port of mt's campaign logits.py) pixel for pixel, and view 0
  equals predict.read_square.
- em: em_prior equals dev/107's em_prior (eps 0.01) exactly.
- backoff: backoff_top equals dev/126's backoff on tol256 test rows with theta.npz; calibrate equals dev/126's
  _calibrate on tol256 validation rows; the shipped files hold theta.npz / theta99.npz's thresholds exactly.
- images: one view through specialise.logits equals Release.predict; TTA3, a list, the EM prior and back-off run.
- head: a small head trained on tol256 images; torch_head's logits equal predict.score's to 1e-4, and the head
  saved and read back with predict.load_head gives the same logits.
- isolated: everything but train_head runs without torch, timm or mini_trainer imported.
- shipped (not in `all`; run on the built folder): predict.restrict selects the rows of specialise.rows_for, case
  ignored; `predict.py FOLDER --taxa FILE --csv OUT --batch 16` equals Release.predict on the restricted head; the
  folder ships no specialise.py or back-off files, and its README has the taxa guide and no model.onnx sentence.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = Path("/data/au761367/lepinet/tol_bundle_sp/release_final")
BACKOFF = Path("/data/au761367/benchmarks/tol_backoff")
TOL = Path("/data/datasets/tol256/images")
THREADS = 4


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sp(release):
    sys.path[:0] = [str(release), str(HERE)]
    import predict  # noqa: F401
    import specialise
    return specialise


def _images(n_species=8, per=30, seed=0):
    """Lepidoptera species of ToL's head with at least `per` images in tol256 -> {lineage: [paths]}."""
    labels = json.loads((RELEASE / "heads/tol.json").read_text())["labels"][0]
    rng = np.random.default_rng(seed)
    lep = [s for s in labels if "|Lepidoptera|" in s]
    out = {}
    for i in rng.permutation(len(lep)):
        d = TOL / lep[i].rsplit("|", 1)[-1]
        files = sorted(d.glob("*.jpg")) if d.is_dir() else []
        if len(files) >= per:
            out[lep[i]] = [str(f) for f in files[:per]]
        if len(out) == n_species:
            break
    return out


def thresholds(a):
    out = Path(a.out) / "backoff"
    out.mkdir(parents=True, exist_ok=True)
    ranks = json.loads((RELEASE / "heads/tol.json").read_text())["ranks"]
    for src, pct in (("theta.npz", 95), ("theta99.npz", 99)):
        z = dict(np.load(BACKOFF / src))
        keep = {f"theta_{r}": z[f"theta_{r}"] for r in range(len(ranks))}
        keep.update(pooled=z["pooled"], target=z["target"], min_n=z["min_n"], ranks=np.array(ranks))
        np.savez_compressed(out / f"thresholds_{pct}.npz", **keep)
        print(f"thresholds_{pct}.npz: target {float(z['target'])}, min_n {int(z['min_n'])}, pooled "
              f"{np.round(z['pooled'], 4).tolist()}, {sum(len(keep[f'theta_{r}']) for r in range(len(ranks))):,} taxa")


def check_views(a, sp):
    from PIL import Image
    import predict
    d117 = _module("d117", ROOT / "dev/117_broad_taxa_gpu.py")
    paths = [p for ps in _images(4, 3).values() for p in ps]
    for p in paths:
        got = sp.read_views(p, 256, sp.TTA3)
        img = d117.decode(p)
        for k, v in enumerate(["r0", "rot-30bm_pad25", "rot30bm_pad25"]):
            want = d117.read_square_image(Image.fromarray(np.ascontiguousarray(d117.VIEWS[v](img)).transpose(1, 2, 0)))
            assert np.array_equal(got[k], want), (p, v)
        assert np.array_equal(got[0], predict.read_square(p, 256)), p
    print(f"views: {len(paths)} images x 3 views identical to dev/117's tta3bm; view 0 = predict.read_square")


def check_em(a, sp):
    d107 = _module("d107", ROOT / "dev/107_population_probes.py")
    rng = np.random.default_rng(0)
    for n, c in ((500, 40), (3000, 400)):
        p = rng.dirichlet(np.full(c, 0.1), size=n).astype(np.float32)
        assert np.array_equal(sp.em_prior(p), d107.em_prior(p, eps=0.01)), (n, c)
    print("em: identical to dev/107's em_prior (eps 0.01) on two random sets")


def check_backoff(a, sp):
    import pyarrow.parquet as pq
    d126 = _module("d126", ROOT / "dev/126_tol_backoff.py")
    cols = [f"{k}_{r}" for r in range(7) for k in ("i0", "p0", "label_idx")]
    for name, theta_file, pct in (("theta.npz", "thresholds_95.npz", 95), ("theta99.npz", "thresholds_99.npz", 99)):
        ref = dict(np.load(BACKOFF / name))
        if a.stage:
            got = sp.load_thresholds(Path(a.stage) / "backoff" / theta_file)
            for r in range(7):
                assert np.array_equal(got[f"theta_{r}"], ref[f"theta_{r}"]), (theta_file, r)
            assert np.array_equal(got["pooled"], ref["pooled"])
        d = next(pq.ParquetFile(BACKOFF / "test.parquet").iter_batches(batch_size=a.rows, columns=cols)).to_pandas()
        want = d126.backoff(d, ref)
        top = [d[f"i0_{r}"].to_numpy() for r in range(7)]
        prob = [d[f"p0_{r}"].to_numpy() for r in range(7)]
        got = sp.backoff_top(top, prob, ref)
        assert all(np.array_equal(g, w) for g, w in zip(got, want)), name
        print(f"backoff {pct}: {len(d):,} test rows, answers identical to dev/126 "
              f"(answered {np.mean(got[0] < 7):.4f}, at species {np.mean(got[0] == 0):.4f})")
    v = next(pq.ParquetFile(BACKOFF / "val.parquet").iter_batches(batch_size=a.rows, columns=cols)).to_pandas()
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        want = d126._calibrate(v, 0.95, 30)
    got = sp.calibrate([v[f"i0_{r}"].to_numpy() for r in range(7)], [v[f"p0_{r}"].to_numpy() for r in range(7)],
                       [v[f"label_idx_{r}"].to_numpy() for r in range(7)], 0.95, 30)
    for r in range(7):
        assert np.array_equal(got[f"theta_{r}"], want[f"theta_{r}"]), r
    assert np.array_equal(got["pooled"], want["pooled"])
    print(f"calibrate: {len(v):,} validation rows, thresholds identical to dev/126's _calibrate")


def check_images(a, sp):
    import predict
    release = predict.Release(a.release, threads=THREADS)
    sets = _images(3, 2, seed=1)
    paths = [p for ps in sets.values() for p in ps]
    one = sp.logits(release, paths)
    ref = release.predict(paths, top=1)
    for k, name in enumerate(release.head.ranks):
        pr = predict.softmax(one[k])
        for i in range(len(paths)):
            lab, p = ref[i][name][0]
            j = int(pr[i].argmax())
            assert release.head.labels[k][j] == lab and abs(pr[i, j] - p) < 1e-5, (name, i)
    feats = sp.features(release, paths, sp.TTA3)
    tta = sp.logits(release, paths, views=sp.TTA3, feats=feats)
    assert np.allclose(sp.logits(release, paths, feats=feats[:, :1])[0], one[0], atol=1e-4)
    species = [s.rsplit("|", 1)[-1] for s in sets] + ["Pieris rapae", "Noctuidae", "Not_a_species"]
    head, missing = sp.restrict(release.head, species)
    listed = sp.logits(release, paths, head=head, feats=feats[:, :1])
    prior = sp.em_prior(predict.softmax(listed[0]))
    with_p = sp.with_prior(listed, head, prior)
    theta = sp.load_thresholds(Path(a.stage) / "backoff/thresholds_95.npz") if a.stage else dict(np.load(BACKOFF / "theta.npz"))
    answers = sp.backoff(one, release.head, theta)
    truth = [s for s, ps in sets.items() for _ in ps]
    top = lambda z, h: [h.labels[0][j] for j in z[0].argmax(1)]
    print(f"images: one view = Release.predict at all 7 ranks ({len(paths)} images); list of {len(species)} taxa -> "
          f"{len(head.labels[0])} species, cannot name {missing}; prior over the list sums to {prior.sum():.6f}")
    for i, p in enumerate(paths):
        print(f"  {truth[i].rsplit('|', 1)[-1]:32s} one {top(one, release.head)[i].rsplit('|', 1)[-1]:28s} "
              f"tta3 {top(tta, release.head)[i].rsplit('|', 1)[-1]:28s} list {top(listed, head)[i].rsplit('|', 1)[-1]:28s} "
              f"backoff {answers[i]['rank'] if answers[i] else None}:{answers[i]['taxon'].rsplit('|', 1)[-1] if answers[i] else ''}"
              f" {answers[i]['probability'] if answers[i] else 0:.3f}")
    assert missing == ["Not_a_species"], missing
    assert all(np.isfinite(z).any(axis=1).all() for z in with_p)
    idx = sp.indices(release.head, truth + ["Animalia|Nowhere|x|y|z|Genus|Genus_novus"])
    assert [release.head.labels[0][i] for i in idx[0][:-1]] == truth and idx[0][-1] == -1 and idx[1][-1] == -1
    assert all(release.head.labels[k][idx[k][0]] == "|".join(truth[0].split("|")[:7 - k]) for k in range(7))
    own = sp.calibrate(*sp.tops(one), [x[:-1] for x in idx], 0.95, 1)
    assert len(own["pooled"]) == 7
    print("indices: true taxa at all 7 ranks, -1 for an unknown lineage; calibrate runs on them")


def check_head(a, sp):
    import torch
    import predict
    release = predict.Release(a.release, threads=THREADS)
    sets = _images(8, 30)
    train, val = [], []
    for lineage, ps in sets.items():
        train += [(p, lineage) for p in ps[:20]]
        val += [(p, lineage) for p in ps[20:]]
    ft = sp.features(release, [p for p, _ in train])[:, 0]
    fv = sp.features(release, [p for p, _ in val])[:, 0]
    head = sp.train_head(ft, [s for _, s in train], ranks=release.head.ranks, epochs=30, batch=32, device="cpu",
                         log_every=10)
    with torch.no_grad():
        tl = [z.numpy() for z in sp.torch_head(head)(torch.from_numpy(fv))]
    nl = predict.score(fv, head)[1]
    diff = max(float(np.abs(t - n).max()) for t, n in zip(tl, nl))
    assert diff < 1e-4, diff
    with tempfile.TemporaryDirectory() as tmp:
        sp.save_head(head, Path(tmp) / "mine.safetensors")
        back = predict.load_head(Path(tmp) / "mine.safetensors", Path(tmp) / "mine.json")
        nb = predict.score(fv, back)[1]
        assert all(np.array_equal(x, y) for x, y in zip(nl, nb))
        assert back.labels == head.labels and back.ranks == head.ranks
    yv = np.array([head.labels[0].index(s) for _, s in val])
    acc = float((nl[0].argmax(1) == yv).mean())
    full = release.head
    tol_pred = [full.labels[0][j] for j in predict.score(fv, full)[1][0].argmax(1)]
    tol_acc = float(np.mean([p == s for p, (_, s) in zip(tol_pred, val)]))
    print(f"head: {len(train)} training / {len(val)} validation images, {len(sets)} species; torch vs predict.score "
          f"max logit difference {diff:.1e}; save/load identical; validation top-1 {acc:.3f} (ToL's own head, all "
          f"190,199 species: {tol_acc:.3f})")


def check_isolated(a, sp):
    code = f"""
import sys; sys.path[:0] = [{str(a.release)!r}, {str(HERE)!r}]
import numpy as np, predict, specialise as sp
paths = {[p for ps in _images(1, 1, seed=2).values() for p in ps]!r}
r = predict.Release({str(a.release)!r}, threads={THREADS})
h, _ = sp.restrict(r.head, ["Lepidoptera"])
z = sp.logits(r, paths, head=h, views=sp.TTA3)
z = sp.with_prior(z, h, sp.em_prior(predict.softmax(z[0])))
bad = sorted(m for m in ("torch", "timm", "mini_trainer", "lepinet") if m in sys.modules)
sys.exit("imported " + ", ".join(bad) if bad else 0)
"""
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    print("isolated: list, TTA3 and the EM prior ran with no torch, timm, mini_trainer or lepinet imported")


def check_shipped(a, sp):
    import csv
    import predict
    folder = Path(a.release)
    assert not (folder / "specialise.py").exists() and not (folder / "backoff").exists(), "minimal release ships extras"
    readme = (folder / "README.md").read_text()
    assert "## Restrict the model to your taxa" in readme and "model.onnx" not in readme, "README sections"
    release = predict.Release(folder, threads=THREADS)
    head = release.head
    cases = [(["Lepidoptera"], ["lepidoptera"]),
             (["Noctuidae", "Agrotis segetum", "Bombus terrestris", "Nonexistent taxon"],
              ["NOCTUIDAE", "agrotis_segetum", "Bombus Terrestris", "Nonexistent taxon"]),
             (["Plantae|Tracheophyta"], ["plantae|tracheophyta"])]
    for ref_names, names in cases:
        rows, ref_missing = sp.rows_for(head, ref_names)
        mine, missing = predict.restrict(head, names)
        assert mine.labels[0] == [head.labels[0][i] for i in sorted(rows)], names
        assert len(missing) == len(ref_missing), (missing, ref_missing)
    try:
        predict.restrict(head, ["Nonexistent taxon"])
        raise AssertionError("restrict accepted a list with no known taxon")
    except ValueError:
        pass
    groups = _images(2, 20, seed=3)
    taxa = ["# my site", "", *(lin.rsplit("|", 2)[-2] for lin in groups), "Nonexistent taxon"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for k, paths in enumerate(groups.values()):
            (tmp / "photos" / f"night{k}").mkdir(parents=True)
            for path in paths:
                (tmp / "photos" / f"night{k}" / Path(path).name).symlink_to(path)
        (tmp / "taxa.txt").write_text("\n".join(taxa) + "\n")
        done = subprocess.run([sys.executable, "-I", str(folder / "predict.py"), str(tmp / "photos"), "--taxa",
                               str(tmp / "taxa.txt"), "--csv", str(tmp / "out.csv"), "--batch", "16"],
                              capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": str(THREADS)})
        assert done.returncode == 0, done.stderr[-2000:]
        assert "Nonexistent taxon" in done.stderr, "missing names not reported"
        with open(tmp / "out.csv") as f:
            rows = list(csv.DictReader(f))
        assert list(rows[0]) == ["path"] + [c for r in head.ranks for c in (r, f"{r}_probability")], list(rows[0])
        paths = sorted(str(q) for q in (tmp / "photos").rglob("*.jpg"))
        assert len(rows) == len(paths), (len(rows), len(paths))
        local, _ = predict.restrict(head, taxa[2:])
        expected = dict(zip((str(Path(q).resolve()) for q in paths), release.predict(paths, head=local)))
        worst = 0.0
        for row in rows:
            want = expected[str(Path(row["path"]).resolve())]
            for r in head.ranks:
                assert row[r] == want[r][0][0], (row["path"], r, row[r], want[r][0][0])
                worst = max(worst, abs(float(row[f"{r}_probability"]) - want[r][0][1]))
        assert worst < 1e-4, worst
    print(f"shipped: restrict = rows_for on {len(cases)} lists (case ignored); CLI on {len(rows)} images in "
          f"batches of 16 = Release.predict at {len(head.ranks)} ranks (max probability diff {worst:.1e})")


CHECKS = {"views": check_views, "em": check_em, "backoff": check_backoff, "images": check_images,
          "head": check_head, "isolated": check_isolated, "shipped": check_shipped}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["thresholds", "all", *CHECKS])
    p.add_argument("--release", default=str(RELEASE))
    p.add_argument("--stage", default=None, help="staging folder with backoff/ (checks the shipped thresholds)")
    p.add_argument("--out", default=None, help="thresholds: staging folder")
    p.add_argument("--rows", type=int, default=300_000)
    a = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
    if a.cmd == "thresholds":
        return thresholds(a)
    sp = _sp(a.release)
    for name in ([c for c in CHECKS if c != "shipped"] if a.cmd == "all" else [a.cmd]):
        CHECKS[name](a, sp)
    print("ALL PASSED" if a.cmd == "all" else "PASSED")


if __name__ == "__main__":
    main()
