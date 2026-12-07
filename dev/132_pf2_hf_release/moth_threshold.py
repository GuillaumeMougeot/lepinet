"""A moth threshold for the release's kim17 output, chosen on Kim's held-out sites by moth F2, then read on AMI-Traps.

    python -I -B dev/132_pf2_hf_release/moth_threshold.py

Rule: moth when P(Lepidoptera Macros) + P(Lepidoptera Micros) >= t (kim17 = PK1's gated head with the map's split),
and then the larger of the two; otherwise the best of the other 15 categories and Other. t is chosen by moth F2
(beta = 2: F = 5 P R / (4 P + R)) on Kim's crops pooled, each predicted by the head fitted on the other two sites
(kim_head.py --save-oof, pad25bm). AMI-Traps (ami_traps_check.py's logits) is read at the chosen t only. Writes
/data/au761367/lepinet/pi_family/moth_threshold.json.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OOF = Path("/data/au761367/lepinet/pi_family/kim_head/pad25bm_lepmap_oof.npy")
OUT = Path("/data/au761367/lepinet/pi_family/moth_threshold.json")
GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


def decide(g, t, mac, mic):
    lep = g[:, mac] + g[:, mic]
    rest = g.copy()
    rest[:, [mac, mic]] = -1
    return np.where(lep >= t, np.where(g[:, mac] >= g[:, mic], mac, mic), rest.argmax(1))


def prf(moth, says):
    tp, fp, fn = (says & moth).sum(), (says & ~moth).sum(), (~says & moth).sum()
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(float(p), 4), "recall": round(float(r), 4),
            "f1": round(float(2 * p * r / (p + r)), 4), "f2": round(float(5 * p * r / (4 * p + r)), 4)}


def macro16(y, p):
    f = []
    for c in range(16):
        tp = ((y == c) & (p == c)).sum()
        d = (y == c).sum() + (p == c).sum()
        f.append(2 * tp / d if d else 0.0)
    return float(np.mean(f))


def main():
    spec = importlib.util.spec_from_file_location("vk", ROOT / "dev/132_pf2_hf_release/vs_kim.py")
    V = importlib.util.module_from_spec(spec)
    sys.modules["vk"] = V
    spec.loader.exec_module(V)
    cats = json.loads(V.KIM17.read_text())["categories"]
    mac, mic = cats.index("Lepidoptera Macros"), cats.index("Lepidoptera Micros")
    idx = pd.read_csv(ROOT / "data/broad_taxa/index.csv", keep_default_na=False)
    y, site = idx.label.astype(int).to_numpy(), idx.trap.str[:2].to_numpy()
    g = np.load(OOF)
    ok = np.isfinite(g).all(1)
    g, y, site = g[ok], y[ok], site[ok]
    moth = np.isin(y, [mac, mic])
    res = {"kim": {"n": int(len(y)), "moth_share": round(float(moth.mean()), 4), "argmax": {}, "grid": {}}}
    pa = g.argmax(1)
    res["kim"]["argmax"] = {**prf(moth, np.isin(pa, [mac, mic])),
                            "macro16_mean3": round(np.mean([macro16(y[site == s], pa[site == s]) for s in ("LV", "OH", "SS")]), 4)}
    for t in GRID:
        p = decide(g, t, mac, mic)
        res["kim"]["grid"][str(t)] = {**prf(moth, np.isin(p, [mac, mic])),
                                      "macro16_mean3": round(np.mean([macro16(y[site == s], p[site == s]) for s in ("LV", "OH", "SS")]), 4)}
    t_star = max(GRID, key=lambda t: (res["kim"]["grid"][str(t)]["f2"], t))   # ties: the stricter
    res["t"] = float(t_star)
    print("Kim, argmax:", res["kim"]["argmax"])
    for t in GRID:
        print(f"  t={t:.2f}", res["kim"]["grid"][str(t)])
    print("chosen t =", t_star, res["kim"]["grid"][str(t_star)])
    # AMI-Traps at argmax and at t*
    crops = json.loads((V.AOUT / "crops.json").read_text())
    X = np.asarray(np.load(V.AOUT / "logits.npy"), np.float32)
    Pm, Ph, _ = V._pf2(X)
    G = Ph.copy()
    lep = Pm[:, [mac, mic]]
    share = lep / np.maximum(lep.sum(1, keepdims=True), 1e-12)
    G[:, [mac, mic]] = (G[:, mac] + G[:, mic])[:, None] * share
    b = json.loads((V.AMI / "insect_crops/binary_labels.json").read_text())
    reg = np.array([b[c]["region"] for c in crops])
    am = np.array([b[c]["label"] == "Moth" for c in crops])
    res["ami"] = {}
    for name, p in (("argmax", G.argmax(1)), (f"t={t_star}", decide(G, t_star, mac, mic))):
        for r in ("WesternEurope", "NorthEasternAmerica", "CentralAmerica"):
            sel = reg == r
            res["ami"][f"{r}|{name}"] = prf(am[sel], np.isin(p[sel], [mac, mic]))
            print("AMI", r, name, res["ami"][f"{r}|{name}"])
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
