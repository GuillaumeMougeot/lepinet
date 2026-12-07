"""PF2 (+ the fixed kim17 map, + PK1's head) against Kim Bjerge's published broad-taxon classifier, off his domain.
CPU only, at most 4 threads. Run with `python -I -B` so that importing the release's predict.py writes no cache.

    python -I -B dev/132_pf2_hf_release/vs_kim.py ami-kim   # his model on AMI-Traps' crops (after ami_traps_check.py)
    python -I -B dev/132_pf2_hf_release/vs_kim.py photos    # PF2 on BT6's 27,898 ToL test photos, margin framing
    python -I -B dev/132_pf2_hf_release/vs_kim.py score

His model: `dhc_best_128.pth` and his preprocessing (squash to 128 px), as dev/118 (BT6) runs it; on BT6's photos
his logits are BT6's own (data/broad_taxa/reverse/emb). PF2: the release's Release (margin framing) and score();
"map" = argmax over 17 of the family probabilities summed per category (kim17); "head" = PK1's released head, gated
by the map's Other (P16 x (1 - P(Other))). A Kim category is a moth answer when it is Lepidoptera Macros or Micros.
AMI-Traps, per region: moth recall, non-moth recall, balanced accuracy; macro or micro on the moths whose family kim17
places in one of the two (ami_traps_check.py's definitions). Photos, as BT6: macro-F1 over the categories present
(Vegetation excluded from the sample), as shipped (an answer of Vegetation or Other is wrong) and restricted to the 15
arthropod categories.
"""

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REL = Path("/data/au761367/lepinet/hf_pf2_stage")
HEAD = Path("/data/au761367/lepinet/pi_family/kim_head/pad25bm_head.npz")
KIM17 = Path("/home/au761367/codes/mini_trainer/.worktrees/lepinet-integration/.agents/local/campaign/tol/pf2/kim17.json")
AMI = Path("/data/au761367/benchmarks/ami/ami_traps")
AOUT = Path("/data/au761367/lepinet/pi_family/ami_traps")
POUT = Path("/data/au761367/lepinet/pi_family/photos")
BT6 = ROOT / "data/broad_taxa/reverse"
IMAGES = Path("/data/datasets/tol256/images")
LEP = ("Lepidoptera Macros", "Lepidoptera Micros")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def ami_kim(a):
    import torch
    torch.set_num_threads(4)
    D = _load("bt118", ROOT / "dev/118_broad_taxa_reverse.py")
    crops = json.loads((AOUT / "crops.json").read_text())
    kim = D._kim_model()
    out = np.zeros((len(crops), 16), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(crops), 64):
            x = torch.stack([D._squash128(AMI / "insect_crops" / c) for c in crops[s:s + 64]])
            out[s:s + len(x)] = kim(x).numpy()
            if (s // 64) % 100 == 0:
                print(f"{s + len(x):,}/{len(crops):,} {(s + len(x)) / (time.time() - t0):.1f}/s", flush=True)
    np.save(AOUT / "kim_logits.npy", out)


def photos(a):
    P = _load("release_predict", REL / "predict.py")
    rel = P.Release(REL, framing="margin", threads=4)
    idx = pd.read_csv(BT6 / "index.csv", keep_default_na=False)
    POUT.mkdir(parents=True, exist_ok=True)
    path, done_path = POUT / "logits.npy", POUT / "done.json"
    if path.exists():
        logits, done = np.load(path, mmap_mode="r+"), json.loads(done_path.read_text())
    else:
        logits, done = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(idx), 3062)), 0
    t0 = time.time()
    for s in range(done, len(idx), 64):
        paths = [IMAGES / p for p in idx.path.to_numpy()[s:s + 64]]
        features, _ = rel.embed(paths)
        logits[s:s + len(paths)] = P.score(features, rel.head)[1][0].astype(np.float16)
        if (s // 64) % 50 == 0:
            logits.flush()
            done_path.write_text(json.dumps(s + len(paths)))
            print(f"{s + len(paths):,}/{len(idx):,} {(s + len(paths) - done) / (time.time() - t0):.1f}/s", flush=True)
    logits.flush()
    done_path.write_text(json.dumps(len(idx)))


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _pf2(X):
    """Family logits -> (17-way probabilities of the map, 17-way probabilities of the gated head)."""
    m = json.loads(KIM17.read_text())
    onehot = np.eye(17, dtype=np.float32)[np.asarray(m["family_category"])]
    P17 = np.concatenate([_softmax(X[i:i + 4096]) @ onehot for i in range(0, len(X), 4096)])
    z = np.load(HEAD)
    p16 = _softmax(((X - z["mu"]) / z["sd"]) @ z["W"] + z["b"])
    po = P17[:, 16:17]
    return P17, np.concatenate([(1 - po) * p16, po], 1), m["categories"]


def _macro(y, p, present):
    f1 = []
    for c in present:
        tp = ((y == c) & (p == c)).sum()
        d = (y == c).sum() + (p == c).sum()
        f1.append(2 * tp / d if d else 0.0)
    return float(np.mean(f1))


def score(a):
    res = {}
    # AMI-Traps: three models, per region
    crops = json.loads((AOUT / "crops.json").read_text())
    X = np.asarray(np.load(AOUT / "logits.npy"), np.float32)
    Pm, Ph, cats = _pf2(X)
    K = np.load(AOUT / "kim_logits.npy")
    pred = {"kim": K.argmax(1), "pf2_map": Pm.argmax(1), "pf2_head": Ph.argmax(1)}   # Kim's 16 = kim17's first 16
    binary = json.loads((AMI / "insect_crops/binary_labels.json").read_text())
    fine = json.loads((AMI / "insect_crops/fgrained_labels.json").read_text())
    region = np.array([binary[c]["region"] for c in crops])
    moth = np.array([binary[c]["label"] == "Moth" for c in crops])
    tax = {}
    with open(AMI / "metadata/ami-traps_taxonomy_map.csv", newline="") as f:
        for r in csv.DictReader(f):
            tax[(r["name"], r["rank"])] = r["FAMILY"]
    labels = json.loads((REL / "heads/main.json").read_text())["labels"][0]
    m = json.loads(KIM17.read_text())
    name_cat = {str(l).split("|")[-1]: int(c) for l, c in zip(labels, m["family_category"]) if cats[c] in LEP}
    true_cat = np.full(len(crops), -1)
    for i, c in enumerate(crops):
        f = fine.get(c)
        if f and f["taxon_rank"] != "ORDER":
            fam = f["label"] if f["taxon_rank"] == "FAMILY" else tax.get((f["label"], f["taxon_rank"]), "")
            true_cat[i] = name_cat.get(fam, -1)
    lep = [cats.index(c) for c in LEP]
    res["ami"] = {}
    for r in ("CentralAmerica", "NorthEasternAmerica", "WesternEurope"):
        sel = region == r
        fm = sel & (true_cat >= 0)
        row = {"crops": int(sel.sum()), "moths": int((sel & moth).sum()), "moths_with_family": int(fm.sum())}
        for k, p in pred.items():
            sm = np.isin(p, lep)
            rm, rn = float(sm[sel & moth].mean()), float((~sm[sel & ~moth]).mean())
            row[k] = {"moth_recall": round(rm, 4), "nonmoth_recall": round(rn, 4), "balanced_acc": round((rm + rn) / 2, 4),
                      "macro_micro_acc": round(float((p[fm] == true_cat[fm]).mean()), 4)}
        res["ami"][r] = row
        print("AMI", r, json.dumps(row), flush=True)
    # BT6's photos: his logits from BT6, PF2's from photos()
    idx = pd.read_csv(BT6 / "index.csv", keep_default_na=False)
    y = idx.cat.to_numpy()
    kl = []
    for f in sorted((BT6 / "emb").glob("shard_*.npz")):
        with np.load(f) as d:
            kl.append(d["kim_logits"])
    kl = np.concatenate(kl)
    X = np.asarray(np.load(POUT / "logits.npy"), np.float32)
    assert len(kl) == len(X) == len(y)
    Pm, Ph, _ = _pf2(X)
    present = sorted(set(y.tolist()))
    veg, other = cats.index("Vegetation"), 16
    res["photos"] = {"n": int(len(y))}
    for k, s in {"kim": kl, "pf2_map": Pm, "pf2_head": Ph}.items():
        for mode in ("as_shipped", "15_way"):
            s2 = np.array(s, np.float32)
            if mode == "15_way":
                s2[:, veg] = -np.inf
                if s2.shape[1] == 17:
                    s2[:, other] = -np.inf
            p = s2.argmax(1)
            res["photos"][f"{k}|{mode}"] = {"f1": round(_macro(y, p, present), 4), "acc": round(float((p == y).mean()), 4),
                                            "vegetation_or_other": round(float(np.isin(p, [veg, other]).mean()), 4)}
            print("photos", k, mode, res["photos"][f"{k}|{mode}"], flush=True)
    (AOUT.parent / "vs_kim_scores.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["ami-kim", "photos", "score"])
    a = ap.parse_args()
    {"ami-kim": ami_kim, "photos": photos, "score": score}[a.step](a)


if __name__ == "__main__":
    main()
