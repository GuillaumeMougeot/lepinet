"""Weight interpolation between ToL v2's trunk and its untrained start (WiSE-FT; owner GO 2026-12-04).

    theta(alpha) = (1 - alpha) * theta_DINOv3 + alpha * theta_v2

theta_DINOv3 is timm's vit_large_patch16_dinov3.lvd1689m (v2's exact start, from the local Hugging Face cache, no
download); theta_v2 is the final release's trunk.safetensors (last_e30.pt). Each alpha becomes a release folder that
dev/116 reads through the release's torch trunk: the interpolated trunk.safetensors, v2's own head (hard links), v2's
predict.py, and config.json with the interpolation recorded and the ONNX entries removed.

    .venv/bin/python dev/129_weight_interpolation.py build --alpha 0.5 0.75 0.25   # -> OUT/a050, a075, a025
    .venv/bin/python dev/129_weight_interpolation.py check --alpha 0.5             # formula on every tensor; ends match

Journal: journal/2026-12-01-why-does-tol-v2-trail-v1-on-bioclip-2s-benchmarks.md (v3 direction).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # the weights are in the local cache; no download, no token

V2 = Path("/data/au761367/lepinet/tol_bundle_sp/release_final")
OUT = Path("/data/au761367/lepinet/wiseft")
START = "vit_large_patch16_dinov3.lvd1689m"


def ends():
    import timm
    from safetensors.torch import load_file
    cfg = json.loads((V2 / "config.json").read_text())
    assert cfg["trunk"]["backbone"] == f"timm:{START}", cfg["trunk"]["backbone"]
    s0 = timm.create_model(START, pretrained=True, num_classes=0).state_dict()
    s1 = load_file(str(V2 / cfg["trunk"]["safetensors"]))
    assert s0.keys() == s1.keys(), (s0.keys() ^ s1.keys())
    for k in s0:
        assert s0[k].shape == s1[k].shape and s0[k].dtype == s1[k].dtype, k
    return s0, s1


def mix(s0, s1, alpha: float) -> dict:
    return {k: ((1 - alpha) * s0[k].float() + alpha * s1[k].float()).to(s1[k].dtype).contiguous()
            if s1[k].is_floating_point() else s1[k].clone() for k in s1}


def name(alpha: float) -> str:
    return f"a{round(alpha * 100):03d}"


def build(a) -> None:
    from safetensors.torch import save_file
    s0, s1 = ends()
    moved = [k for k in s1 if s1[k].is_floating_point() and not (s0[k] == s1[k]).all()]
    print(f"{len(s1)} tensors, {len(moved)} changed by training; non-float: "
          f"{[k for k in s1 if not s1[k].is_floating_point()]}", flush=True)
    cfg = json.loads((V2 / "config.json").read_text())
    for alpha in a.alpha:
        dst = OUT / name(alpha)
        (dst / "heads").mkdir(parents=True, exist_ok=True)
        f = dst / "trunk.safetensors"
        save_file(mix(s0, s1, alpha), str(f))
        for h in (V2 / "heads").iterdir():
            if not (dst / "heads" / h.name).exists():
                os.link(h, dst / "heads" / h.name)
        shutil.copy(V2 / "predict.py", dst / "predict.py")
        c = json.loads(json.dumps(cfg))
        c["trunk"]["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
        for k in ("onnx", "onnx_fp16"):
            c["trunk"].pop(k, None)
        c["files"] = {k: v for k, v in c.get("files", {}).items() if not k.startswith("trunk")}
        c["interpolation"] = {"alpha": alpha, "formula": "(1 - alpha) * start + alpha * end",
                              "start": f"timm:{START}", "end": str(V2), "end_checkpoint": cfg["source"]["checkpoint"],
                              "head": "v2's own (heads/ hard-linked)", "script": "dev/129_weight_interpolation.py"}
        (dst / "config.json").write_text(json.dumps(c, indent=1))
        print(f"{name(alpha)}: {dst}", flush=True)


def check(a) -> None:
    """The formula on every tensor of each built folder, and alpha 0 / 1 reproducing the two ends exactly."""
    from safetensors.torch import load_file
    s0, s1 = ends()
    for k, v in mix(s0, s1, 0.0).items():
        assert (v == s0[k]).all(), k
    for k, v in mix(s0, s1, 1.0).items():
        assert (v == s1[k]).all(), k
    for alpha in a.alpha:
        got = load_file(str(OUT / name(alpha) / "trunk.safetensors"))
        want = mix(s0, s1, alpha)
        bad = [k for k in want if not (got[k] == want[k]).all()]
        assert not bad, bad[:5]
        print(f"{name(alpha)}: {len(got)} tensors match the formula; ends reproduce exactly", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for n, fn in (("build", build), ("check", check)):
        sp = sub.add_parser(n)
        sp.set_defaults(fn=fn)
        sp.add_argument("--alpha", type=float, nargs="+", required=True)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
