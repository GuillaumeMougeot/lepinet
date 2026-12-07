"""The release card's diagram of the prediction pipelines: writes pipeline.svg (text as paths, so it looks the same
everywhere) next to this file, and a PNG preview to the path given.

    python -I -B dev/132_pf2_hf_release/pipeline_diagram.py PREVIEW.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

W, H = 920, 640
STYLE = {  # fill, edge
    "in": ("#f6f8fa", "#8c959f"),
    "net": ("#ddf4ff", "#0969da"),
    "op": ("#fff8c5", "#9a6700"),
    "out": ("#dafbe1", "#1a7f37"),
}
INK, GREY = "#1f2328", "#57606a"

fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
fig.patch.set_facecolor("white")
ax.add_patch(FancyBboxPatch((1, 1), W - 2, H - 2, boxstyle="round,pad=0,rounding_size=12", fc="white", ec="#d0d7de"))


def box(x, y, w, h, kind, title, lines=(), mono=None):
    fc, ec = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", fc=fc, ec=ec, lw=1.2))
    cx = x + w / 2
    ys = [y + 22 + 19 * i for i in range(1 + len(lines) + (mono is not None))]
    ax.text(cx, ys[0], title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK)
    for yy, s in zip(ys[1:], lines):
        ax.text(cx, yy, s, ha="center", va="center", fontsize=9, color="#424a53")
    if mono:
        ax.text(cx, ys[-1], mono, ha="center", va="center", fontsize=8.5, color="#424a53", family="monospace")


def arrow(x0, y0, x1, y1, head=True):
    ax.annotate("", (x1, y1), (x0, y0),
                arrowprops=dict(arrowstyle="-|>" if head else "-", color=GREY, lw=1.4, shrinkA=0, shrinkB=0,
                                mutation_scale=12))


def label(x, y, s):
    ax.text(x, y, s, ha="left", va="center", fontsize=9, color=GREY)


box(280, 20, 360, 58, "in", "Crop of one object", ["cut from a trap image by a detector"])
arrow(460, 78, 460, 128)
label(472, 103, "framing: margin (default), crop or square; read at 256 × 256 px")
box(280, 128, 360, 58, "net", "Trunk · EfficientNetV2-S", mono="trunk.onnx or trunk.safetensors")
arrow(640, 157, 690, 157)
box(690, 128, 216, 58, "out", "Embedding (1,280-d)", ["retrieval and few-shot use"])
arrow(460, 186, 460, 236)
label(472, 211, "features (1,280)")
box(280, 236, 360, 58, "net", "Main head · cosine classifier", mono="heads/main.safetensors")
arrow(460, 294, 460, 334, head=False)
label(472, 316, "3,062 family scores (logits)")
arrow(155, 334, 765, 334, head=False)
for cx in (155, 460, 765):
    arrow(cx, 334, cx, 370)
box(12, 370, 286, 98, "op", "Taxonomic ranks",
    ["softmax over the 3,062 families", "each higher rank: the sum of its families"], mono="heads/main.json (lineages)")
box(317, 370, 286, 98, "op", "kim17 · learned head",
    ["standardise, linear 3,062 → 16, softmax", "scaled by 1 − P(Other) *"], mono="heads/main.kim17.safetensors")
box(622, 370, 286, 98, "op", "kim17_map · fixed table",
    ["each family belongs to one category", "probabilities summed; no training"], mono="heads/main.kim17_map.json")
for cx in (155, 460, 765):
    arrow(cx, 468, cx, 506)
box(12, 506, 286, 58, "out", "Family to kingdom", ["family · order · class · phylum · kingdom"])
box(317, 506, 286, 58, "out", "Kim's 16 categories + Other", ["for trap crops"])
box(622, 506, 286, 58, "out", "Kim's 16 categories + Other", ["for photos"])
label(14, 592, "* P(Other): the probability of the Other class plus that of every family outside Kim's 16 categories (from the fixed table).")
label(14, 612, "  Lepidoptera Macros and Micros share their total in the fixed table's proportions.")

out = Path(__file__).with_name("pipeline.svg")
plt.rcParams["svg.hashsalt"] = "pipeline"   # reproducible ids
fig.savefig(out, format="svg", metadata={"Date": None})
fig.savefig(sys.argv[1], dpi=100)
print(out, out.stat().st_size)
