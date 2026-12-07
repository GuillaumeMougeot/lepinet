"""Does PK1's Kim head transfer outside Denmark? PF2 on AMI-Traps' crops through the release's own reader and graph.

    taskset -c 0-3 python -I -B dev/132_pf2_hf_release/ami_traps_check.py \
        --release /data/au761367/lepinet/hf_pf2_stage --head HEAD.npz --kim17 kim17.json --out OUT

AMI-Traps (ECCV 2024, `insect_crops`): every crop is labelled Moth or Non-Moth (binary_labels.json) with a region;
14,105 moths also carry a taxon (fgrained_labels.json), whose family comes from metadata/ami-traps_taxonomy_map.csv.
Family logits: predict.py's Release (margin framing, model trunk.onnx) and score(). Two ways to Kim's 16 + Other:
  map   argmax over 17 of the family probabilities summed per category (kim17), what predict.py ships now;
  head  the released head (HEAD.npz: mu, sd, W, b) on the logits, gated: P16 x (1 - P(Other)), P(Other) from the map.
Scores per region: (a) moth or not, a moth answer being Lepidoptera Macros or Micros: moth recall, non-moth recall,
balanced accuracy (their mean); (b) on moths whose family kim17 places in Macros or Micros: the share answered with
that category. Writes OUT/logits.npy (fp16), OUT/crops.json and OUT/scores.json; resumable by blocks.
"""

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

AMI = Path("/data/au761367/benchmarks/ami/ami_traps")
LEP = ("Lepidoptera Macros", "Lepidoptera Micros")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--kim17", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("release_predict", a.release / "predict.py")
    P = importlib.util.module_from_spec(spec)
    sys.modules["release_predict"] = P
    spec.loader.exec_module(P)
    rel = P.Release(a.release, framing="margin", threads=a.threads)
    assert rel.framing == "margin"
    binary = json.loads((AMI / "insect_crops/binary_labels.json").read_text())
    fine = json.loads((AMI / "insect_crops/fgrained_labels.json").read_text())
    crops = sorted(binary, key=lambda k: int(k.split(".")[0]))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "crops.json").write_text(json.dumps(crops))
    path = a.out / "logits.npy"
    done_path = a.out / "done.json"
    if path.exists():
        logits = np.load(path, mmap_mode="r+")
        done = json.loads(done_path.read_text())
    else:
        logits = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(crops), 3062))
        done = 0
    t0 = time.time()
    for s in range(done, len(crops), a.batch):
        names = crops[s:s + a.batch]
        features, _ = rel.embed([AMI / "insect_crops" / n for n in names])
        logits[s:s + len(names)] = P.score(features, rel.head)[1][0].astype(np.float16)
        if (s // a.batch) % 50 == 0:
            logits.flush()
            done_path.write_text(json.dumps(s + len(names)))
            print(f"{s + len(names):,}/{len(crops):,} crops, {(s + len(names) - done) / (time.time() - t0):.1f}/s", flush=True)
    logits.flush()
    done_path.write_text(json.dumps(len(crops)))
    X = np.asarray(logits, np.float32)
    # the two ways to Kim's categories
    m = json.loads(a.kim17.read_text())
    cats, fam_cat = m["categories"], np.asarray(m["family_category"])
    onehot = np.eye(17, dtype=np.float32)[fam_cat]
    P17 = np.concatenate([P.softmax(X[i:i + 4096]) @ onehot for i in range(0, len(X), 4096)])
    z = np.load(a.head)
    z16 = ((X - z["mu"]) / z["sd"]) @ z["W"] + z["b"]
    p16 = P.softmax(z16)
    po = P17[:, 16:17]
    pred = {"map": P17.argmax(1), "head": np.concatenate([(1 - po) * p16, po], 1).argmax(1)}
    # truth: moth or not; for moths, Kim's category of the family
    region = np.array([binary[c]["region"] for c in crops])
    moth = np.array([binary[c]["label"] == "Moth" for c in crops])
    tax = {}
    with open(AMI / "metadata/ami-traps_taxonomy_map.csv", newline="") as f:
        for r in csv.DictReader(f):
            tax[(r["name"], r["rank"])] = r["FAMILY"]
    fam_name = [str(l).split("|")[-1] for l in rel.head.labels[0]]
    name_cat = {}
    for j, n in enumerate(fam_name):
        if cats[fam_cat[j]] in LEP:
            name_cat[n] = int(fam_cat[j])
    true_cat = np.full(len(crops), -1)
    unmatched = {}
    for i, c in enumerate(crops):
        f = fine.get(c)
        if not f or f["taxon_rank"] == "ORDER":
            continue
        fam = f["label"] if f["taxon_rank"] == "FAMILY" else tax.get((f["label"], f["taxon_rank"]), "")
        if fam in name_cat:
            true_cat[i] = name_cat[fam]
        else:
            unmatched[fam] = unmatched.get(fam, 0) + 1
    lep_ids = [cats.index(c) for c in LEP]
    res = {"n": len(crops), "unmatched_families": unmatched}
    for r in ("CentralAmerica", "NorthEasternAmerica", "WesternEurope"):
        sel = region == r
        res[r] = {"crops": int(sel.sum()), "moths": int((sel & moth).sum()), "moths_with_family": int((sel & (true_cat >= 0)).sum())}
        for k, p in pred.items():
            says_moth = np.isin(p, lep_ids)
            rm, rn = says_moth[sel & moth].mean(), (~says_moth[sel & ~moth]).mean()
            fm = sel & (true_cat >= 0)
            res[r][k] = {"moth_recall": round(float(rm), 4), "nonmoth_recall": round(float(rn), 4),
                         "balanced_acc": round(float((rm + rn) / 2), 4),
                         "macro_micro_acc": round(float((p[fm] == true_cat[fm]).mean()), 4) if fm.any() else None,
                         "other": int((p[sel] == 16).sum())}
        print(r, json.dumps(res[r]), flush=True)
    (a.out / "scores.json").write_text(json.dumps(res, indent=1))
    print("unmatched families (crops):", sorted(unmatched.items(), key=lambda x: -x[1])[:15], flush=True)


if __name__ == "__main__":
    main()
