"""CPU latency of family-model candidates on a Raspberry Pi 5 (owner, 2026-12-04: no AI accelerator).

Timing only: the weights are random, so the graphs have the real compute but say nothing about accuracy. Each graph is
what a PF1-style release would ship: uint8 [B, 3, 256, 256] in, preprocessing inside the graph (/255, bilinear resample
to 224 with align_corners, as the ToL release's identity grid; ImageNet mean and std), the trunk, then a J4b-style
cosine head over 3,060 families (linear hidden layer, L2 normalisation, unit prototypes with learned magnitude and
bias). Coarser ranks are sums over families, done outside the graph (negligible).

Two precisions per trunk: fp32, and int8 (ONNX Runtime static QDQ, per-channel weights, convolutions and matrix
products only; the cosine head stays fp32, as in the lepinet export).

    .venv/bin/python dev/130_pi_latency.py export            # workstation: writes OUT (graphs + this script)
    python3 pi_latency.py bench                               # on the Pi, in OUT: pip install onnxruntime numpy

`bench` needs only numpy and onnxruntime. It times batch 1 and 8 at 1 and 4 threads, prints a table and writes
bench_<host>.csv next to the graphs.
"""
from __future__ import annotations

import argparse
import csv
import platform
import shutil
import socket
import time
from pathlib import Path

import numpy as np

OUT = Path("/data/au761367/lepinet/pi_family/latency")
FAMILIES = 3060
READ, SIZE = 256, 224
# name -> (library, model id, feature width); random weights, timing only
TRUNKS = {"effv2_s": ("torchvision", "efficientnet_v2_s", 1280),
          "effv2_b2": ("timm", "tf_efficientnetv2_b2", 1408),
          "effv2_b0": ("timm", "tf_efficientnetv2_b0", 1280)}


def _module(name: str):
    import timm
    import torch
    import torch.nn.functional as F
    import torchvision

    lib, mid, width = TRUNKS[name]
    if lib == "torchvision":
        net = getattr(torchvision.models, mid)(weights=None)
        trunk = torch.nn.Sequential(net.features, net.avgpool, torch.nn.Flatten())
    else:
        trunk = timm.create_model(mid, pretrained=False, num_classes=0)

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = torch.nn.Linear(width, width)
            d = torch.nn.functional.normalize(torch.randn(FAMILIES, width), dim=1)
            self.register_buffer("direction", d)
            self.magnitude = torch.nn.Parameter(torch.full((FAMILIES,), 10.0))
            self.bias = torch.nn.Parameter(torch.zeros(FAMILIES))

        def forward(self, f):
            e = F.normalize(self.hidden(f), dim=1)
            return e, e @ self.direction.T * self.magnitude + self.bias

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk, self.head = trunk, Head()
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, images):
            x = images.float() / 255
            x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=True)
            return self.head(self.trunk((x - self.mean) / self.std))

    return Model().eval()


def export(a) -> None:
    import torch
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    import onnx

    torch.manual_seed(0)
    a.out.mkdir(parents=True, exist_ok=True)

    class Calib(CalibrationDataReader):
        def __init__(self):
            rng = np.random.default_rng(0)
            self.batches = iter([{"images": rng.integers(0, 256, (1, 3, READ, READ), dtype=np.uint8)} for _ in range(16)])

        def get_next(self):
            return next(self.batches, None)

    for name in TRUNKS:
        m = _module(name)
        fp32 = a.out / f"{name}_fp32.onnx"
        x = torch.randint(0, 256, (1, 3, READ, READ), dtype=torch.uint8)
        torch.onnx.export(m, (x,), str(fp32), input_names=["images"], output_names=["embedding", "family_logits"],
                          dynamic_axes={"images": {0: "batch"}, "embedding": {0: "batch"}, "family_logits": {0: "batch"}},
                          opset_version=17, dynamo=False)
        prep = a.out / f"{name}_prep.onnx"   # shape inference and constant folding, as ONNX Runtime advises
        quant_pre_process(str(fp32), str(prep))
        graph = onnx.load(str(prep))
        head = [n.name for n in graph.graph.node if n.name.startswith("/head")]
        quantize_static(str(prep), str(a.out / f"{name}_int8.onnx"), Calib(), quant_format=QuantFormat.QDQ,
                        per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                        op_types_to_quantize=["Conv", "MatMul", "Gemm"], nodes_to_exclude=head)
        params = sum(p.numel() for p in m.parameters())
        print(f"{name}: {params / 1e6:.1f} M parameters; fp32 {fp32.stat().st_size / 1e6:.0f} MB, int8 "
              f"{(a.out / f'{name}_int8.onnx').stat().st_size / 1e6:.0f} MB; head nodes kept fp32: {len(head)}", flush=True)
        prep.unlink()
    shutil.copy(__file__, a.out / "pi_latency.py")
    print(f"-> {a.out}", flush=True)


def bench(a) -> None:
    import onnxruntime as ort

    rows = []
    rng = np.random.default_rng(0)
    graphs = sorted(Path(a.dir).glob("*.onnx"))
    print(f"{socket.gethostname()} {platform.machine()} {platform.processor() or ''} onnxruntime {ort.__version__}; "
          f"{len(graphs)} graphs", flush=True)
    print(f"{'graph':<18} {'threads':>7} {'batch':>5} {'ms/batch':>9} {'ms/img':>8} {'img/s':>7}", flush=True)
    for g in graphs:
        for threads in a.threads:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(g), opts, providers=["CPUExecutionProvider"])
            for batch in a.batch:
                x = rng.integers(0, 256, (batch, 3, READ, READ), dtype=np.uint8)
                for _ in range(3):
                    sess.run(None, {"images": x})
                times, t_end = [], time.perf_counter() + a.seconds
                while len(times) < a.min_runs or time.perf_counter() < t_end:
                    t0 = time.perf_counter()
                    sess.run(None, {"images": x})
                    times.append(time.perf_counter() - t0)
                ms = 1000 * float(np.median(times))
                row = {"graph": g.stem, "threads": threads, "batch": batch, "ms_per_batch": round(ms, 2),
                       "ms_per_image": round(ms / batch, 2), "img_per_s": round(1000 * batch / ms, 1), "runs": len(times)}
                rows.append(row)
                print(f"{g.stem:<18} {threads:>7} {batch:>5} {ms:>9.1f} {ms / batch:>8.1f} {1000 * batch / ms:>7.1f}",
                      flush=True)
    out = Path(a.dir) / f"bench_{socket.gethostname()}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.set_defaults(fn=export)
    e.add_argument("--out", type=Path, default=OUT)
    b = sub.add_parser("bench")
    b.set_defaults(fn=bench)
    b.add_argument("--dir", default=".")
    b.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    b.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    b.add_argument("--seconds", type=float, default=10.0, help="time each setting for at least this long")
    b.add_argument("--min-runs", type=int, default=10)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
