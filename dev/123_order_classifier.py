"""The order classifier on any ToL release: one trap crop -> one of Kim Bjerge's 16 AMI categories (his label strings
and ids 0-15, word for word as in the ERDA snapshots' `mcc24` rows) or Other (id 16). dev/120's recipe (BT1-BT7,
journal 2026-11-20), rebuilt so that the release is an argument and the steps read top to bottom.

How one crop is classified (each step is a function below, in this order):
  1. read_crop: the crop padded to a square with the mean of its 2-pixel border ring, then the release's square read
     at 256 px. Padding keeps the whole insect; the centre cut cost 6 points on Kim's crops (BT3).
  2. Model.forward: the release's trunk and ToL's own head. The head gives a probability for each of its 190,199
     species; summed per family, then per group (step 3).
  3. ToL alone: family probabilities summed into Kim's 16 categories by a name mapping written before any score
     (dev/115 V0: Lepidoptera macro/micro by family convention, Diptera by infraorder, Plantae = Vegetation); every
     other family goes to a group named by its ToL order ("outside the 16": snails, fungi, other insect orders).
  4. head (a): multinomial logistic regression on the standardised embedding, fitted on Kim's training list (his
     MCC24 crops, padded read) with C chosen on 10 % of it (`build`).
  5. combine: head (a)'s probabilities times ToL's, renormalised over the 16 (a product of experts). The label is
     the larger of the 16, its score that probability.
  6. Other: when ToL puts more than half its probability outside the 16 (score = that mass), or when the crop is
     blurred (`sharpness` below a threshold; no training, threshold set by eye on contact sheets, dev/124 `sample`).
     The reason is kept in `other_reason`, so the rule can be undone.

    python -I dev/123_order_classifier.py embed-kim --release R --zip broadTaxonClassifier.zip --index index.csv --out K.npz
    python -I dev/123_order_classifier.py build --release R --kim K.npz --index index.csv --out ORDER.npz
    python -I dev/123_order_classifier.py predict --release R --order ORDER.npz --images DIR|ZIP|LIST --out OUT.csv

`predict` takes a folder of crops, a zip of crops or a text file of paths, and writes one row per crop. CPU by default
(4 threads), `--device cuda` on a GPU. dev/124 runs the same Model on the ERDA snapshots.
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
READ = 256                      # the release's read size (asserted against its config)
EPS = 1e-7                      # mini_trainer's cosine clamp
OTHER = 16
KIM = ["Araneae", "Coleoptera", "Diptera Brachycera", "Diptera Nematocera", "Diptera Tipulidae", "Diptera Trichocera",
       "Ephemeroptera", "Hemiptera", "Hymenoptera Other", "Hymenoptera Vespidae", "Lepidoptera Macros",
       "Lepidoptera Micros", "Neuroptera", "Opiliones", "Trichoptera", "Vegetation"]
LABELS = KIM + ["Other"]
OUTSIDE_MAX = 0.5               # Other when ToL's mass outside the 16 is above this (dev/120 combo)
C_GRID = (0.01, 0.03, 0.1, 1, 10, 100)   # dev/115's grid (0.1-100) extended down: on E18 every fold chose its edge, 0.1


def _dev(name, file):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def b115():
    m = _dev("b115", "115_broad_taxa.py")   # Kim's category order, the V0 family mapping, LR, macro F1
    assert [k.replace(" ", "").replace("Trichocera", "Trichoceridae").replace("Macros", "Macro").replace("Micros", "Micro")
            for k in KIM] == m.CATS, "Kim's label strings no longer match dev/115's category order"
    return m


# ------------------------------------------------------------------------------------------------ 1. read
def border_mean(img: np.ndarray) -> tuple[int, ...]:
    """Mean of the 2-pixel border ring of a CHW uint8 image, per channel (dev/117)."""
    ring = np.ones(img.shape[1:], bool)
    ring[2:-2, 2:-2] = False
    return tuple(int(round(float(c))) for c in img[:, ring].mean(1))


def pad_square(img: np.ndarray) -> np.ndarray:
    """CHW uint8 -> square CHW, padded on the short side with the border-ring mean (dev/117)."""
    fill = border_mean(img)
    h, w = img.shape[1:]
    d = abs(h - w)
    pad = ((d // 2, d - d // 2), (0, 0)) if h < w else ((0, 0), (d // 2, d - d // 2))
    return np.stack([np.pad(c, pad, constant_values=f) for c, f in zip(img, fill)])


def read_square_image(image, size: int = READ) -> np.ndarray:
    """The release's read_square on a decoded PIL image: largest centred square, PIL bilinear to size (dev/117)."""
    from PIL import Image
    width, height = image.size
    side = int((width / size if width / size < height / size else height / size) * size)
    left, top = int(0.5 * (width - side)), int(0.5 * (height - side))
    image = image.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(image).transpose(2, 0, 1))


def read_crop(crop_hwc: np.ndarray) -> np.ndarray:
    """An RGB crop (HWC uint8) -> the model's input, CHW uint8 at 256 px: padded to a square, then read."""
    from PIL import Image
    sq = pad_square(np.ascontiguousarray(crop_hwc.transpose(2, 0, 1)))
    return read_square_image(Image.fromarray(np.ascontiguousarray(sq.transpose(1, 2, 0))))


def sharpness(crop_hwc: np.ndarray, side: int = 64) -> tuple[float, float]:
    """Two no-training sharpness measures on the grey crop resized so that its longer side is `side` px (blur relative
    to the insect's size is what makes it unrecognisable; at native resolution large smooth moths scored as blurred,
    dev/124 `sample`, 2026-11-30):
    - lap: variance of the 4-neighbour Laplacian over the variance of the grey levels (contrast-free; low = blurred);
    - edge: the crop's contrast (99th minus 1st percentile of grey) over the 99th percentile of the gradient
      magnitude, about the width in pixels of its sharpest edges (a step blurred over w pixels has gradient
      contrast / w; high = blurred)."""
    from PIL import Image
    h, w = crop_hwc.shape[:2]
    if min(h, w) < 5:
        return float("nan"), float("nan")
    s = side / max(h, w)
    im = Image.fromarray(np.ascontiguousarray(crop_hwc)).resize((max(5, round(w * s)), max(5, round(h * s))),
                                                                Image.Resampling.BILINEAR, reducing_gap=2.0 if s < 1 else None)
    c = np.asarray(im, dtype=np.float32)
    g = 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]   # no BLAS call: safe in many worker processes
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    lap_ratio = float(lap.var() / (g.var() + 1.0))
    gx, gy = g[:-1, 1:] - g[:-1, :-1], g[1:, :-1] - g[:-1, :-1]
    grad = np.sqrt(gx * gx + gy * gy)
    lo, hi = np.percentile(g, [1, 99])
    edge = float((hi - lo) / (np.percentile(grad, 99) + 1e-3))
    return lap_ratio, edge


# ------------------------------------------------------------------------------------------------ 2-5. model
def family_groups(family_labels: list[str]) -> tuple[np.ndarray, list[str]]:
    """ToL families -> groups: Kim's 16 by dev/115's V0 mapping, every other family by its ToL order (dev/120
    raw_groups). Returns (group index per family, names of the groups after the 16)."""
    fc, missing = b115().family_category(family_labels, "V0")
    assert not missing
    names = []
    for path in family_labels:
        p = path.split("|")
        order = p[3] or p[2] or p[1] or p[0]
        # a family left unmapped under one of Kim's orders is a mis-pathed node: named by family, not a second order
        names.append(f"{p[4]} ({p[1]})" if order in ("Lepidoptera", "Diptera", "Hymenoptera") else order)
    extra = sorted({names[i] for i in np.flatnonzero(fc < 0)})
    gid = {n: 16 + k for k, n in enumerate(extra)}
    return np.array([c if c >= 0 else gid[names[i]] for i, c in enumerate(fc)]), extra


class Model:
    """The release's trunk and ToL head in torch (CPU or GPU), with the order head when given. Takes uint8
    [N, 3, 256, 256] images (read_crop's output) and returns numpy arrays, one row per crop."""

    def __init__(self, release, order=None, device="cpu", threads=4, amp=True):
        self.ref = self.ref_label = None
        import timm
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file
        self.torch, self.device = torch, torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(threads)
        release = Path(release)
        cfg = json.loads((release / "config.json").read_text())
        prep, backbone = cfg["preprocessing"], cfg["trunk"]["backbone"]
        assert prep["read_size"] == READ and backbone.startswith("timm:"), (prep, backbone)
        self.release_sha = cfg["trunk"].get("sha256")
        net = timm.create_model(backbone.removeprefix("timm:"), pretrained=False, num_classes=0)
        net.load_state_dict(load_file(str(release / cfg["trunk"]["safetensors"])), strict=True)
        self.net = net.eval().to(self.device)
        self.size = prep["model_size"]
        self.mean = torch.tensor(prep["mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(prep["std"], device=self.device).view(1, 3, 1, 1)
        self.amp = amp and self.device.type == "cuda"
        name = cfg.get("default_head") or next(iter(cfg["heads"]))
        head_file = release / cfg["heads"][name]["file"]
        with safe_open(str(head_file), framework="pt") as h:
            meta = json.loads(h.metadata()["mini_trainer_head"])
            t = {k: h.get_tensor(k) for k in h.keys()}
        labels = json.loads((release / cfg["heads"][name]["labels"]).read_text())["labels"]
        assert meta["ranks"][:3] == ["species", "genus", "family"], meta["ranks"]
        self.after_angle = meta["magnitude_after_angle"]
        self.activation = meta.get("hidden_activation", "leaky_relu")
        dev = self.device
        self.direction = t["direction"].float().to(dev)
        self.magnitude, self.bias = t["magnitude"].float().to(dev), t["bias"].float().to(dev)
        self.hidden = (t["hidden.weight"].float().to(dev), t["hidden.bias"].float().to(dev)) if "hidden.weight" in t else None
        self.scale = float(self.direction.shape[1] - 2) ** 0.5
        species_family = t["parent.1"].long()[t["parent.0"].long()]          # species -> genus -> family
        fgroup, self.extra = family_groups(labels[2])
        self.groups = KIM + self.extra
        self.species_group = torch.from_numpy(fgroup).long()[species_family].to(dev)
        self.species_names = [s.split("|")[-1] for s in labels[0]]
        self.order = None
        if order is not None:
            z = np.load(order, allow_pickle=False)
            assert "joined" not in z.files, ("a joined order head (embedding + an untrained trunk's features) is applied "
                                             "from stored features at merge, not inside Model")
            assert list(z["groups"]) == self.groups, "the order head was built on another release's taxonomy"
            if "trunk_sha256" in z.files and self.release_sha:
                assert str(z["trunk_sha256"]) == self.release_sha, "the order head was fitted on another trunk"
            self.order = {k: torch.from_numpy(z[k]).float().to(dev) for k in ("mu", "sd", "W", "b")}
            self.blur = {"measure": str(z["blur_measure"]), "threshold": float(z["blur_threshold"])} \
                if "blur_measure" in z.files else None

    def forward(self, px) -> dict:
        """uint8 [N, 3, 256, 256] (numpy or torch) -> embedding, ToL's mass per group, ToL's species top 1, and,
        with an order head, head (a)'s probabilities over the 16."""
        torch, F = self.torch, self.torch.nn.functional
        x = torch.as_tensor(px).to(self.device, non_blocking=True).float().div_(255)
        if x.shape[-1] != self.size:   # the release graph's resample: identity grid, bilinear, reflection, corners
            theta = torch.eye(2, 3, device=self.device).expand(len(x), 2, 3)
            grid = F.affine_grid(theta, [len(x), 3, self.size, self.size], align_corners=True)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=True)
        x = (x - self.mean) / self.std
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            f = self.net(x)
        with torch.inference_mode():
            e = f.float()
            if self.hidden is not None:
                e = e @ self.hidden[0].T + self.hidden[1]
                if self.activation == "leaky_relu":
                    e = F.leaky_relu(e, 0.01)
            e = F.normalize(e, dim=1, eps=1e-12)
            cos = e @ self.direction.T
            if self.after_angle:
                z = torch.asin(cos.clamp(-1 + EPS, 1 - EPS)) * self.scale * self.magnitude + self.bias
            else:
                z = torch.asin((cos * self.magnitude).clamp(-1 + EPS, 1 - EPS)) * self.scale + self.bias
            p = torch.softmax(z, dim=1)
            mass = torch.zeros(len(p), len(self.groups), device=self.device).index_add_(1, self.species_group, p)
            sp_p, sp_top = p.max(1)
            # open-set score: the cosine to the nearest of ToL's 190,199 species rows (prototypes since J4b's head);
            # a crop that resembles no known organism (blob, dirt) has a low one, whatever its blur
            out = {"emb": e, "mass": mass, "sp_top": sp_top, "sp_p": sp_p, "max_cos": cos.max(1).values}
            if self.order is not None:
                o = self.order
                out["p_a"] = torch.softmax(((e - o["mu"]) / o["sd"]) @ o["W"] + o["b"], dim=1)
            if self.ref is not None:     # nearest labelled reference crop (Kim's, at trap resolution)
                rc, ri = (e.half() @ self.ref.T).float().max(1)
                out["ref_max_cos"], out["ref_label"] = rc, self.ref_label[ri]
        return {k: v.cpu().numpy() for k, v in out.items()}

    def set_reference(self, emb: np.ndarray, labels: np.ndarray):
        """Labelled reference embeddings (e.g. Kim's crops from `embed-kim`): forward then also returns the cosine to
        the nearest one and its label."""
        torch = self.torch
        r = torch.as_tensor(np.asarray(emb, np.float32), device=self.device)
        self.ref = torch.nn.functional.normalize(r, dim=1).half()
        self.ref_label = torch.as_tensor(np.asarray(labels, np.int64), device=self.device)


def combine(p_a: np.ndarray, mass: np.ndarray, sharp: np.ndarray | None = None, blur=None) -> dict:
    """Steps 5-6: head (a) x ToL over the 16, then Other. Returns label id, score and the reason for Other."""
    inside = mass[:, :16].sum(1)
    logp = np.log(np.maximum(p_a, 1e-30)) + np.log(mass[:, :16] / np.maximum(inside, 1e-30)[:, None] + 1e-6)
    logp -= logp.max(1, keepdims=True)
    p = np.exp(logp)
    p /= p.sum(1, keepdims=True)
    label16 = p.argmax(1)
    label, score = label16, p.max(1)
    reason = np.full(len(p), "", dtype=object)
    out = inside < 1 - OUTSIDE_MAX
    label = np.where(out, OTHER, label)
    score = np.where(out, 1 - inside, score)
    reason[out] = "outside"
    if blur is not None and sharp is not None:
        col = {"lap": 0, "edge": 1}[blur["measure"]]
        s = sharp[:, col]
        blurred = (s < blur["threshold"]) if blur["measure"] == "lap" else (s > blur["threshold"])
        label = np.where(blurred, OTHER, label)
        score = np.where(blurred, 1.0, score)
        reason[blurred] = np.where(reason[blurred] == "", "blur", reason[blurred] + "+blur")
    return {"labelid": label, "score": score, "label16": label16, "p_combo_max": p.max(1), "tol_inside": inside,
            "other_reason": reason}


# ------------------------------------------------------------------------------------------------ commands
def _kim_crops(zip_path, index):
    """Kim's crops in index order, decoded from his zip (folder/file as in dev/115's index.csv)."""
    z = zipfile.ZipFile(zip_path)
    names = {n.split("/")[-2] + "/" + n.split("/")[-1]: n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))}
    for folder, file in zip(index.folder, index.file):
        yield z.read(names[f"{folder}/{file}"])


def _decode(b: bytes) -> np.ndarray:
    from PIL import Image
    with Image.open(io.BytesIO(b)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def embed_kim(a):
    """Every MCC24 crop through the release (padded read): embedding and ToL's group masses, saved for `build`."""
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    idx = pd.read_csv(a.index, keep_default_na=False)
    m = Model(a.release, device=a.device, threads=a.threads)
    crops = _kim_crops(a.zip, idx)
    out, t0, n = {"emb": [], "mass": [], "sp_top": [], "sp_p": [], "max_cos": [], "sharp": [], "hw": []}, time.time(), len(idx)

    def prep(blobs):
        rgb = [_decode(b) for b in blobs]
        return (np.stack([read_crop(c) for c in rgb]), np.array([sharpness(c) for c in rgb], np.float32),
                np.array([c.shape[:2] for c in rgb], np.int32))

    def batches():
        buf = []
        for b in crops:
            buf.append(b)
            if len(buf) == a.batch:
                yield buf
                buf = []
        if buf:
            yield buf

    def consume(fut):
        px, sh, hw = fut.result()
        r = m.forward(px)
        for k in ("emb", "mass", "sp_top", "sp_p", "max_cos"):
            out[k].append(r[k].astype(np.float16) if k == "emb" else r[k])
        out["sharp"].append(sh)
        out["hw"].append(hw)          # crop height and width in pixels, for size-conditional thresholds
        return len(px)

    done = 0
    with ThreadPoolExecutor(a.threads) as pool:     # up to `threads` batches decoded ahead of the model
        pending = []
        for blobs in batches():
            pending.append(pool.submit(prep, blobs))
            if len(pending) >= a.threads:
                done += consume(pending.pop(0))
                if done % (a.batch * 50) < a.batch:
                    print(f"{done:,}/{n:,} crops, {done / (time.time() - t0):.1f}/s", flush=True)
        for f in pending:
            done += consume(f)
    res = {k: np.concatenate(v) for k, v in out.items()}
    assert len(res["emb"]) == n
    np.savez(a.out, groups=np.array(m.groups), trunk_sha256=np.array(m.release_sha or ""), **res)
    print(f"wrote {a.out}: {n:,} crops in {time.time() - t0:.0f} s")


def _choose_c(B, X, y, seed=0):
    """dev/115's rule (macro F1 on a random 10 % of the training part) over C_GRID; prints every score."""
    hold = np.random.default_rng(seed).random(len(y)) < 0.1
    sc = {C: B.macro_prf(y[hold], B.LR(C).fit(X[~hold], y[~hold]).predict(X[hold]))["f1"] for C in C_GRID}
    print("   C on 10 % of the training part:", {k: round(v, 4) for k, v in sc.items()}, flush=True)
    return max(sc, key=sc.get)


def build(a):
    """Fit head (a) on Kim's training list (C chosen on 10 % of it, dev/115), score ToL alone, (a) and the combination on
    his validation list and with each site held out, and save the order head."""
    import pandas as pd
    import torch
    torch.set_num_threads(a.threads)          # inside a UCloud job torch would otherwise size its pool to the host
    B = b115()
    idx = pd.read_csv(a.index, keep_default_na=False)
    k = np.load(a.kim, allow_pickle=False)
    X, y, mass = k["emb"].astype(np.float32), idx.label.to_numpy(), k["mass"]
    if a.raw:   # joined head: the embedding and an untrained trunk's features (dev/125), each L2-normalised
        R = np.load(a.raw).astype(np.float32)
        assert len(R) == len(X)
        X = np.concatenate([X / np.linalg.norm(X, axis=1, keepdims=True), R / np.linalg.norm(R, axis=1, keepdims=True)], 1)
    assert len(X) == len(idx)
    folds = B.fold_masks(idx)
    blur = {"measure": a.measure, "threshold": a.threshold} if a.measure else None   # Other's share on his crops
    res = {}
    # out-of-fold probabilities of head (a): his validation list, and each site predicted by the fit that did not see it
    oof = {f: np.full((len(X), 16), np.nan, np.float16) for f in ("kim", "site")}
    for name, (tr, te) in folds.items():
        if not tr.any() or not te.any():
            continue
        C = _choose_c(B, X[tr], y[tr])
        lr = B.LR(C).fit(X[tr], y[tr])
        p_a = np.exp(lr.logits(X[te]) - lr.logits(X[te]).max(1, keepdims=True))
        p_a /= p_a.sum(1, keepdims=True)
        oof["kim" if name == "kim" else "site"][te] = p_a.astype(np.float16)
        raw = mass[te][:, :16].argmax(1)
        comb = combine(p_a, mass[te], k["sharp"][te], blur)   # scored over the 16 (his labels have no Other)
        res[name] = {"C": C, "n": int(te.sum()), "raw": B.macro_prf(y[te], raw)["f1"], "a": B.macro_prf(y[te], p_a.argmax(1))["f1"],
                     "combo": B.macro_prf(y[te], comb["label16"])["f1"],
                     "other_outside": float(np.mean(comb["other_reason"] == "outside")),
                     "other_blur": float(np.mean([("blur" in r) for r in comb["other_reason"]]))}
        print(name, {kk: round(v, 4) if isinstance(v, float) else v for kk, v in res[name].items()}, flush=True)
    tr = folds["kim"][0]
    C = res["kim"]["C"]
    lr = B.LR(C).fit(X[tr], y[tr])
    np.savez(a.out, mu=lr.mu.astype(np.float32), sd=lr.sd.astype(np.float32), W=lr.W.detach().numpy(), b=lr.b.detach().numpy(),
             C=C, groups=k["groups"], trunk_sha256=k["trunk_sha256"], scores=json.dumps(res),
             oof_kim=oof["kim"], oof_site=oof["site"],
             **({"joined": np.array(str(a.raw_model))} if a.raw else {}))
    print("wrote", a.out)


def _image_source(spec: str):
    p = Path(spec)
    ext = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")
    if p.is_dir():
        files = sorted(q for q in p.rglob("*") if q.suffix.lower() in ext)
        return [str(q) for q in files], (lambda n: q_read(n))
    if p.suffix == ".zip":
        z = zipfile.ZipFile(p)
        names = [n for n in z.namelist() if n.lower().endswith(ext)]
        return names, z.read
    names = [s.strip() for s in p.read_text().splitlines() if s.strip()]
    return names, q_read


def q_read(path):
    return Path(path).read_bytes()


def predict(a):
    """Any set of crops -> one row per crop: our label (Kim's 16 or Other), its score, the reason for Other, ToL's species
    top 1 and its probability, ToL's mass inside the 16, and the two sharpness measures."""
    import pandas as pd
    names, read = _image_source(a.images)
    m = Model(a.release, order=a.order, device=a.device, threads=a.threads)
    rows, t0 = [], time.time()
    for s in range(0, len(names), a.batch):
        part = names[s:s + a.batch]
        rgb = [_decode(read(n)) for n in part]
        px = np.stack([read_crop(c) for c in rgb])
        sh = np.array([sharpness(c) for c in rgb], np.float32)
        r = m.forward(px)
        c = combine(r["p_a"], r["mass"], sh, m.blur)
        for i, n in enumerate(part):
            rows.append({"image": n, "label": LABELS[c["labelid"][i]], "labelid": int(c["labelid"][i]),
                         "score": float(c["score"][i]), "other_reason": c["other_reason"][i],
                         "tol_inside_16": float(c["tol_inside"][i]),
                         "tol_outside_group": m.groups[16 + int(r["mass"][i, 16:].argmax())],
                         "tol_species": m.species_names[int(r["sp_top"][i])], "tol_species_p": float(r["sp_p"][i]),
                         "tol_max_cos": float(r["max_cos"][i]),
                         "sharp_lap": float(sh[i, 0]), "sharp_edge": float(sh[i, 1])})
        print(f"{min(s + a.batch, len(names)):,}/{len(names):,} ({(s + len(part)) / (time.time() - t0):.1f}/s)", flush=True)
    df = pd.DataFrame(rows)
    (df.to_parquet if a.out.endswith(".parquet") else df.to_csv)(a.out, index=False)
    print(f"wrote {a.out}")
    print(df.label.value_counts().to_string())


def set_blur(a):
    """Record the blur rule in an order head file: the measure and its threshold (chosen on dev/124's contact sheets)."""
    z = dict(np.load(a.order, allow_pickle=False))
    z["blur_measure"], z["blur_threshold"] = np.array(a.measure), np.array(a.threshold, dtype=np.float64)
    np.savez(a.order, **z)
    print(f"{a.order}: Other when {a.measure} {'<' if a.measure == 'lap' else '>'} {a.threshold}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["embed-kim", "build", "predict", "set-blur"])
    p.add_argument("--release", type=Path)
    p.add_argument("--order", type=Path, help="order head from `build`")
    p.add_argument("--zip", type=Path, help="Kim's broadTaxonClassifier.zip")
    p.add_argument("--index", type=Path, default=ROOT / "data/broad_taxa/index.csv", help="dev/115's index.csv")
    p.add_argument("--kim", type=Path, help="embed-kim's output")
    p.add_argument("--raw", type=Path, help="build: an untrained trunk's features of Kim's crops (dev/125), joined to the embedding")
    p.add_argument("--raw-model", default="vit_large_patch16_dinov3.lvd1689m", help="build: the timm name behind --raw")
    p.add_argument("--images", help="folder, zip or text file of crop paths")
    p.add_argument("--out")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--measure", choices=["lap", "edge"])
    p.add_argument("--threshold", type=float)
    a = p.parse_args()
    {"embed-kim": embed_kim, "build": build, "predict": predict, "set-blur": set_blur}[a.step](a)


if __name__ == "__main__":
    main()
