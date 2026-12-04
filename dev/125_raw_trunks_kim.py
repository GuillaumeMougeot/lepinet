"""Kim Bjerge's MCC24 crops through the untrained DINOv3 trunks that ToL v1 (ConvNeXt-L) and v2 (ViT-L/16) start from,
read exactly as dev/123 reads a crop for the order head: padded to a square with the border-ring mean, square read at
256 px, resampled in the graph to 224, ImageNet normalisation (dev/116's untrained models). Trunk features per crop,
in index order, fp16.

Check 2 of the order-head question (owner, 2026-12-02): v2's linear order head trails v1's by 0.8 macro F1 with each
site held out; does the starting backbone alone already differ? Fitting and scoring are done on CPU afterwards with
dev/123's procedure (journal/engineering/2026-11-30-labelling-the-ami-erda-detections-at-order-level.md).

    python -I dev/125_raw_trunks_kim.py --zip broadTaxonClassifier.zip --index index.csv --weights DIR --out DIR \\
        [--device cuda] [--batch 256] [--workers 16]

--weights holds `vit_large_patch16_dinov3.lvd1689m.safetensors` and `convnext_large.dinov3_lvd1689m.safetensors`
(timm's files, loaded with no download and no token).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

RAW = {"dinov3_vitl": "vit_large_patch16_dinov3.lvd1689m", "dinov3_cxl": "convnext_large.dinov3_lvd1689m"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    import pandas as pd
    import timm
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(a.workers)
    spec = importlib.util.spec_from_file_location("order_classifier", Path(__file__).with_name("123_order_classifier.py"))
    O = importlib.util.module_from_spec(spec); sys.modules["order_classifier"] = O; spec.loader.exec_module(O)
    idx = pd.read_csv(a.index, keep_default_na=False)
    dev = torch.device(a.device)
    nets = {k: timm.create_model(v, pretrained=True, num_classes=0,
                                 pretrained_cfg_overlay={"file": str(a.weights / f"{v}.safetensors")}).eval().to(dev)
            for k, v in RAW.items()}
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = {k: [] for k in RAW}

    def prep(blobs):
        return np.stack([O.read_crop(O._decode(b)) for b in blobs])

    def batches():
        buf = []
        for b in O._kim_crops(a.zip, idx):
            buf.append(b)
            if len(buf) == a.batch:
                yield buf
                buf = []
        if buf:
            yield buf

    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as pool, torch.inference_mode():
        q = deque()
        it = batches()
        for b in it:                                   # at most 2 x workers batches decoded ahead
            q.append(pool.submit(prep, b))
            if len(q) < 2 * a.workers:
                continue
            done += _run(q.popleft().result(), nets, out, dev, mean, std, F, torch)
            if (done // a.batch) % 50 == 0:
                print(f"{done:,}/{len(idx):,} ({done / (time.time() - t0):.0f}/s)", flush=True)
        while q:
            done += _run(q.popleft().result(), nets, out, dev, mean, std, F, torch)
    a.out.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        f = np.concatenate(v)
        assert len(f) == len(idx)
        np.save(a.out / f"{k}_padsq.npy", f.astype(np.float16))
        print(k, f.shape, "->", a.out / f"{k}_padsq.npy")
    print(f"{done:,} crops in {time.time() - t0:.0f} s")


def _run(px, nets, out, dev, mean, std, F, torch):
    x = torch.from_numpy(px).to(dev).float().div(255)
    grid = F.affine_grid(torch.eye(2, 3, device=dev).expand(len(x), 2, 3), [len(x), 3, 224, 224], align_corners=True)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=True)
    x = (x - mean) / std
    for k, net in nets.items():
        out[k].append(net(x).float().cpu().numpy())
    return len(px)


if __name__ == "__main__":
    main()
