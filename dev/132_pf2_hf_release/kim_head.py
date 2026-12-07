"""PK1: a learned head for Kim Bjerge's 16 categories on PF2's frozen trunk, against the fixed family -> category map.

    taskset -c 0-3 python dev/132_pf2_hf_release/kim_head.py --logits DIR --view padsqbm --kim17 kim17.json --out OUT

Input: e-pf2's logits of PF2 on Kim's MCC24 crops (DIR/<view>.npy, fp16 logits minus each crop's maximum, the maxima
in <view>.max.npy, rows in DIR/crops.json order), realigned to data/broad_taxa/index.csv. The head is dev/115's
multinomial logistic regression (inputs standardised on the training part, L2, torch L-BFGS), C chosen by dev/123's
rule (macro-F1 on a random 10 % of the training part, dev/123's grid). Each site (LV, OH, SS) is predicted by the fit
on the other two (dev/115's fold_masks), as BT12. Scored per site and pooled, accuracy and macro-F1 over the 16
(a prediction of Other is wrong; sklearn, zero_division 0):
  map_top   the top family's category (kim17), mt's scoring of e-pf2;
  map_sum   argmax over 17 of the family probabilities summed per category, what predict.py ships;
  head      argmax of the head over the 16;
  head_gate Other's probability from map_sum, the 16 from the head times 1 - P(Other); argmax over 17.
  head_gate_lepmap  head_gate, with its Lepidoptera probability (Macros + Micros) split between the two in map_sum's
            proportions: Kim's macro / micro line is a family rule, which the map applies exactly.
Then the release head: one fit on every crop with a site, C by the same rule. Writes OUT/<view>_scores.json and
OUT/<view>_head.npz (mu, sd, W, b, C, categories). CPU only; peak about 5 GB.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

L = Path(__file__).resolve().parents[2]
C_GRID = (0.01, 0.03, 0.1, 1, 10, 100)   # dev/123's grid


def b115():
    spec = importlib.util.spec_from_file_location("b115", L / "dev/115_broad_taxa.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["b115"] = m
    spec.loader.exec_module(m)
    return m


def choose_c(B, X, y, seed=0):
    hold = np.random.default_rng(seed).random(len(y)) < 0.1
    sc = {C: B.macro_prf(y[hold], B.LR(C).fit(X[~hold], y[~hold]).predict(X[hold]))["f1"] for C in C_GRID}
    print("   C on 10 % of the training part:", {k: round(v, 4) for k, v in sc.items()}, flush=True)
    return max(sc, key=sc.get)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", type=Path, required=True)
    ap.add_argument("--view", default="padsqbm")
    ap.add_argument("--kim17", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="", help="suffix of the scores file")
    ap.add_argument("--no-release", action="store_true", help="score only; do not refit or rewrite the release head")
    ap.add_argument("--save-oof", action="store_true", help="save the out-of-fold head_gate_lepmap probabilities (N x 17)")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    B = b115()
    t0 = time.time()
    idx = pd.read_csv(L / "data/broad_taxa/index.csv", keep_default_na=False)
    y = idx.label.astype(int).to_numpy()
    key = (idx.folder + "/" + idx.file).to_numpy()
    crops = json.loads((a.logits / "crops.json").read_text())
    pos = pd.Index(crops).get_indexer(key)
    assert (pos >= 0).all() and len(crops) == len(key), "crops differ from index.csv"
    m = json.loads(a.kim17.read_text())
    cats, fam_cat = m["categories"], np.asarray(m["family_category"])
    assert len(cats) == 17 and cats[16] == "Other" and len(fam_cat) == 3062
    raw = np.load(a.logits / f"{a.view}.npy", mmap_mode="r")
    mx = np.load(a.logits / f"{a.view}.max.npy")
    assert raw.shape == (len(crops), 3062)
    X = np.asarray(raw[pos], np.float32)
    X += mx[pos, None]                                  # the logits themselves (fp16s stores them minus the maximum)
    # the map: family probabilities summed per category, and the top family's category
    onehot = np.eye(17, dtype=np.float32)[fam_cat]     # 3,062 x 17: each family to its category
    P17 = np.concatenate([softmax(X[s:s + 8192]) @ onehot for s in range(0, len(X), 8192)])
    preds = {"map_top": fam_cat[X.argmax(1)], "map_sum": P17.argmax(1)}
    preds["head"] = np.full(len(X), -1)
    preds["head_gate"] = np.full(len(X), -1)
    preds["head_gate_lepmap"] = np.full(len(X), -1)   # the gated head, Lepidoptera split into Macros / Micros by the map
    MAC, MIC = cats.index("Lepidoptera Macros"), cats.index("Lepidoptera Micros")
    oof = np.full((len(X), 17), np.nan, np.float32)
    folds = {k: v for k, v in B.fold_masks(idx).items() if k != "kim"}
    chosen = {}
    for name, (tr, te) in folds.items():
        print(f"{name}: train {tr.sum():,}, test {te.sum():,} ({time.time() - t0:.0f} s)", flush=True)
        C = choose_c(B, X[tr], y[tr])
        lr = B.LR(C).fit(X[tr], y[tr])
        ph = softmax(lr.logits(X[te]))
        po = P17[te, 16:17]
        preds["head"][te] = ph.argmax(1)
        g = np.concatenate([(1 - po) * ph, po], 1)
        preds["head_gate"][te] = g.argmax(1)
        lep = P17[te][:, [MAC, MIC]]
        share = lep / np.maximum(lep.sum(1, keepdims=True), 1e-12)
        g[:, [MAC, MIC]] = (g[:, MAC] + g[:, MIC])[:, None] * share
        preds["head_gate_lepmap"][te] = g.argmax(1)
        oof[te] = g
        chosen[name] = C
        print(f"   C = {C}; {name} head macro-F1 {B.macro_prf(y[te], ph.argmax(1))['f1']:.4f} ({time.time() - t0:.0f} s)",
              flush=True)
    res = {"view": a.view, "C": chosen, "kim17_sha256": hashlib.sha256(a.kim17.read_bytes()).hexdigest()}
    site = idx.trap.str[:2].to_numpy()
    for k, p in preds.items():
        r = {}
        for s in ("LV", "OH", "SS"):
            sel = site == s
            q = B.macro_prf(y[sel], p[sel])
            r[s] = {"acc": round(q["accuracy"], 4), "f1": round(q["f1"], 4), "n": q["n"], "pred_other": int((p[sel] == 16).sum())}
        r["mean3"] = {"acc": round(np.mean([r[s]["acc"] for s in ("LV", "OH", "SS")]), 4),
                      "f1": round(np.mean([r[s]["f1"] for s in ("LV", "OH", "SS")]), 4)}
        sel = site != ""
        q = B.macro_prf(y[sel], p[sel])
        r["pooled"] = {"acc": round(q["accuracy"], 4), "f1": round(q["f1"], 4), "n": q["n"],
                       "per_class_f1": {c: round(v["f1"], 4) for c, v in q["per_class"].items()}}
        res[k] = r
        print(f"{k:9s} mean of 3 sites F1 {r['mean3']['f1']:.4f} acc {r['mean3']['acc']:.4f} | "
              + " | ".join(f"{s} {r[s]['f1']:.4f}/{r[s]['acc']:.4f}" for s in ("LV", "OH", "SS")), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.view}{a.tag}_scores.json").write_text(json.dumps(res, indent=1))
    if a.save_oof:
        np.save(a.out / f"{a.view}{a.tag}_oof.npy", oof)   # index.csv row order; NaN for the 12 crops without a site
    if a.no_release:
        return
    # the release head: every crop with a site
    sel = site != ""
    C = choose_c(B, X[sel], y[sel])
    lr = B.LR(C).fit(X[sel], y[sel])
    np.savez(a.out / f"{a.view}_head.npz", mu=lr.mu.astype(np.float32), sd=lr.sd.astype(np.float32),
             W=lr.W.detach().numpy(), b=lr.b.detach().numpy(), C=C, categories=np.array(cats[:16]), view=a.view)
    print(f"release head C = {C}, written; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
