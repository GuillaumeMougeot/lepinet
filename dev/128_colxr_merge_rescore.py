"""ToL against the specialists on the Global Lepidoptera test fold, with COL XR synonyms merged (owner, 2026-12-04).

TL13 counted 286 species ToL v2 cannot name: 162 without a ToL class and 124 GBIF keys that share a ToL class (one COL XR
name) with another key. ToL answers the shared class with one key, so it is always wrong on the other. This merges every
key that maps to a ToL class into that class, for labels and every model's predictions alike, and re-scores.

Species, zero threshold, labelled macro (per-class F1 on all rows, averaged over classes with a test image); paired
class bootstrap of the macro, as mt's eval/tol/vocab_check.py. The unmerged scores are printed first: they must
reproduce TL13 (bundle 0.9301, VD 0.9275 on the 11,755 ToL-nameable species).

    .venv/bin/python dev/128_colxr_merge_rescore.py [REPS]
"""
import sys

import numpy as np
import pandas as pd

E3 = "/data/au761367/otto_eval/e3"
MAP = ("/home/au761367/codes/mini_trainer/.worktrees/lepinet-integration/.agents/local/campaign/eval/tol/"
       "map_species.csv")
FILES = {"bundle": "tol_bundle_sp/testfold/mini_metric.lepinet.csv", "tol_full": "tol/testfold/mini_metric.lepinet.v2.csv",
         "y1": "v2s_bu_y1_sh_s42/testfold/mini_metric.csv", "vd": "dinov3_bu_s42_test/mini_metric.csv",
         "j4b": "v2s_bu_j4b_sh_s42/testfold/mini_metric.csv"}
REF = "bundle"
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rng = np.random.default_rng(0)


def load(path):
    parts = [c[c.level == 0] for c in pd.read_csv(path, usecols=["filename", "level", "label", "prediction"],
                                                  dtype={"label": str, "prediction": str, "filename": str},
                                                  chunksize=2_000_000)]
    d = pd.concat(parts).drop(columns="level")
    d["filename"] = d.filename.str.rsplit("/", n=1).str[-1]
    return d.set_index("filename")


def compare(frames, label):
    f0 = frames[REF]
    classes = pd.Index(sorted(set(f0.label) | set().union(*(set(f.prediction) for f in frames.values()))))
    lab = classes.get_indexer(f0.label)
    K = len(classes)
    f1 = {}
    for r, f in frames.items():
        pred = classes.get_indexer(f.prediction)
        n = np.bincount(lab, None, K)
        npred = np.bincount(pred, None, K)
        tp = np.bincount(lab, lab == pred, K)
        f1[r] = (2 * tp / np.where(n + npred > 0, n + npred, 1))[n > 0]
    S = len(f1[REF])
    draws = rng.integers(0, S, (reps, S))
    print(f"{label}: {len(lab):,} images, {S:,} classes; labelled macro "
          + ", ".join(f"{r} {v.mean():.4f}" for r, v in f1.items()))
    for r in frames:
        if r == REF:
            continue
        d = f1[REF] - f1[r]
        lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
        print(f"  {REF} - {r} {d.mean() * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}] points")


m = pd.read_csv(MAP, dtype={"speciesKey": str})
mapped = m[m.tol_class.notna()]
to_class = dict(zip(mapped.speciesKey, mapped.tol_class))
canon = set(mapped.sort_values("n_train", ascending=False, kind="stable").drop_duplicates("tol_class").speciesKey)

frames = {r: load(f"{E3}/{f}") for r, f in FILES.items()}
rows = frames[REF].index
assert rows.is_unique and len(rows) == 629_742, len(rows)
frames = {r: f.loc[rows].reset_index(drop=True) for r, f in frames.items()}
assert all((f.label.values == frames[REF].label.values).all() for f in frames.values())

labs = frames[REF].label
voc = pd.Index(labs.unique())
in_class = voc.isin(list(to_class))
merged_away = in_class & ~voc.isin(list(canon))
print(f"test fold: {len(labs):,} images, {len(voc):,} label species; without a ToL class {(~in_class).sum()}; "
      f"sharing a ToL class with another key {merged_away.sum()}")

# Unmerged: must reproduce TL13.
keep = labs.isin(canon).to_numpy()
compare({r: f[keep].reset_index(drop=True) for r, f in frames.items()}, "unmerged, ToL-nameable species")
compare(frames, "unmerged, all species")


def merge(s):
    return s.map(lambda k: to_class.get(k, k))


mframes = {r: pd.DataFrame({"label": merge(f.label), "prediction": merge(f.prediction)}) for r, f in frames.items()}
mlabs = mframes[REF].label
nameable = labs.isin(list(to_class)).to_numpy()
print(f"merged: {mlabs.nunique():,} classes, of which ToL can name {mlabs[nameable].nunique():,}")
compare({r: f[nameable].reset_index(drop=True) for r, f in mframes.items()}, "merged, ToL-nameable classes")
compare(mframes, "merged, all classes")
