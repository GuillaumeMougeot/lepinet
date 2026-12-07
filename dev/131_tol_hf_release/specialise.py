"""Specialise the Tree of Life model to one project: five tools, four of them without training.

    from predict import Release
    import specialise as sp

    release = Release(".")                                    # trunk.onnx + the 190,199-species head
    head, missing = sp.restrict(release.head, ["Noctuidae", "Pieris rapae"])   # 1. a taxon list
    ranks = sp.logits(release, paths, head, views=sp.TTA3)   # 2. three test-time views, logits averaged
    prior = sp.em_prior(sp.softmax(ranks[0]))                 # 3. the site's species frequencies, no labels
    ranks = sp.with_prior(ranks, head, prior)
    answers = sp.backoff(ranks, head, thresholds)             # 4. the finest rank that is confident enough
    new = sp.train_head(features, lineages)                   # 5. a head of your own on the frozen trunk (torch)

Each tool is a port of the code that produced the numbers in README.md: the same arithmetic, checked against it.
Everything except `train_head` needs only numpy, onnxruntime, pillow and safetensors.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from predict import EPS, Head, Release, logsumexp_by_parent, read_square, score, softmax, subset

# ------------------------------------------------------------------------------------------- 1. a taxon list


def rows_for(head: Head, taxa) -> tuple[np.ndarray, list[str]]:
    """Rows of the finest rank under any of `taxa`, and the taxa the head cannot name.

    A taxon is a name at any rank ("Noctuidae", "Agrotis", "Agrotis segetum"; spaces or underscores) or a lineage
    prefix ("Animalia|Arthropoda|Insecta|Lepidoptera") when a name is ambiguous across kingdoms.
    """
    lineages = head.labels[0]
    names = [t.strip().replace(" ", "_") for t in taxa]
    plain = {n for n in names if "|" not in n}
    prefixes = tuple(n for n in names if "|" in n)
    found, rows = set(), []
    for i, lineage in enumerate(lineages):
        parts = lineage.split("|")
        hit = plain.intersection(parts)
        pre = [p for p in prefixes if lineage == p or lineage.startswith(p + "|")]
        if hit or pre:
            rows.append(i)
            found.update(hit, pre)
    return np.asarray(rows, dtype=np.int64), [t for t, n in zip(taxa, names) if n not in found]


def restrict(head: Head, taxa) -> tuple[Head, list[str]]:
    """The head restricted to `taxa` (a species list, or whole genera, families...): softmax then renormalises over
    them, so the model can only answer a listed taxon. Returns the head and the taxa it cannot name."""
    rows, missing = rows_for(head, taxa)
    if not len(rows):
        raise ValueError("none of the taxa is in the head")
    return subset(head, rows), missing


# --------------------------------------------------------------------------------------- 2. test-time views


def _border_mean(image: np.ndarray) -> tuple[int, ...]:
    ring = np.ones(image.shape[1:], bool)
    ring[2:-2, 2:-2] = False
    return tuple(int(round(float(c))) for c in image[:, ring].mean(1))


def rotate_pad(image: np.ndarray, degrees: float, padding: float = 0.25) -> np.ndarray:
    """Rotation on an expanded canvas, then padding by `padding` of each side, both filled with the mean colour of
    the image's outer 2-pixel ring. uint8 [3, H, W] in and out."""
    fill = _border_mean(image)
    rotated = np.asarray(Image.fromarray(image.transpose(1, 2, 0)).rotate(
        degrees, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=fill)).transpose(2, 0, 1)
    h, w = rotated.shape[1:]
    y, x = int(np.ceil(h * padding)), int(np.ceil(w * padding))
    return np.stack([np.pad(c, ((y, y), (x, x)), constant_values=f) for c, f in zip(rotated, fill)])


def _square(image: Image.Image, size: int) -> np.ndarray:
    """predict.read_square on an image already decoded."""
    width, height = image.size
    side = int((width / size if width / size < height / size else height / size) * size)
    left, top = int(0.5 * (width - side)), int(0.5 * (height - side))
    image = image.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(image).transpose(2, 0, 1))


ONE = (0,)
TTA3 = (0, -30, 30)   # "tta3bm" in our results: the image, and +-30 degrees with 25 % border-mean padding


def read_views(path, size: int, views=TTA3) -> np.ndarray:
    """uint8 [len(views), 3, size, size]: each view (0 = the plain image) read as `predict.read_square` reads."""
    with Image.open(path) as im:
        im = im.convert("RGB")
    out = []
    for degrees in views:
        if degrees == 0:
            out.append(_square(im, size))
        else:
            arr = rotate_pad(np.asarray(im).transpose(2, 0, 1), degrees)
            out.append(_square(Image.fromarray(np.ascontiguousarray(arr.transpose(1, 2, 0))), size))
    return np.stack(out)


def features(release: Release, paths, views=ONE, batch: int = 32) -> np.ndarray:
    """Trunk features, float32 [N, len(views), F]. On a GPU, `Release(folder, trunk="trunk_fp16.onnx")` with
    onnxruntime-gpu installed is about twice as fast."""
    out = []
    for i in range(0, len(paths), batch):
        x = np.concatenate([read_views(p, release.read_size, views) for p in paths[i:i + batch]])
        (f,) = release.session.run(["features"], {"images": x})
        out.append(f.reshape(-1, len(views), f.shape[-1]))
    return np.concatenate(out).astype(np.float32)


def rank_logits(species: np.ndarray, head: Head) -> list[np.ndarray]:
    """Species logits -> logits at every rank (logsumexp of children), finest first."""
    ranks = [species]
    for parent, size in zip(head.parents, head.sizes[1:]):
        ranks.append(logsumexp_by_parent(ranks[-1], parent, size))
    return ranks


def logits(release: Release, paths, head: Head | None = None, views=ONE, batch: int = 32,
           feats: np.ndarray | None = None) -> list[np.ndarray]:
    """Logits at every rank, finest first, with the species logits averaged over the views (`views=TTA3` for
    test-time augmentation). Pass `feats` from `features` to skip the trunk."""
    head = head or release.head
    feats = features(release, paths, views, batch) if feats is None else feats
    n, v, f = feats.shape
    species = score(feats.reshape(n * v, f), head)[1][0].reshape(n, v, -1).mean(axis=1)
    return rank_logits(species, head)


# ------------------------------------------------------------------------------------------ 3. estimated prior


def em_prior(p: np.ndarray, iters: int = 50, eps: float = 0.01, source: np.ndarray | None = None) -> np.ndarray:
    """Maximum-likelihood species frequencies of an unlabelled set of images, the model's posteriors held fixed
    (Saerens, Latinne and Decaestecker 2002). `p`: species probabilities [N, C] of every image from the site,
    labelled or not (`softmax(logits[0])`). `eps` adds that many pseudo-images to every species (0.01 in our
    results); `source` is the training prior (None: uniform). Returns the prior [C], summing to 1."""
    n, c = p.shape
    src = np.full(c, 1.0 / c) if source is None else source
    extra = np.full(c, float(eps))
    pi = np.full(c, 1.0 / c)
    p = p.astype(np.float32, copy=False)
    for _ in range(iters):
        r = (pi / src).astype(np.float32)
        d = np.maximum(p @ r, 1e-30)
        s = r.astype(np.float64) * (p.T @ (1.0 / d).astype(np.float32))
        pi = (s + extra) / (s.sum() + extra.sum())
    return pi


def with_prior(ranks: list[np.ndarray], head: Head, prior: np.ndarray) -> list[np.ndarray]:
    """Logits at every rank with log(prior) added to the species logits (Bayes' rule for a new class prior; the
    training prior is taken as uniform, as in our results). A zero prior counts as 1e-30, so no rank is all -inf."""
    return rank_logits(ranks[0] + np.log(np.maximum(prior, 1e-30)).astype(np.float32), head)


# ---------------------------------------------------------------------------------------------- 4. back-off


def load_thresholds(path) -> dict:
    """A thresholds file: theta_0..theta_R (one threshold per taxon and rank, inf = never confident), pooled."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def backoff_top(top: list[np.ndarray], prob: list[np.ndarray], theta: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rule on each rank's top taxon and its probability -> (rank, taxon index, probability) per image; rank =
    number of ranks when no rank is confident. Answer at the first rank r whose top taxon t has p >= theta_r[t]."""
    n, ranks = len(top[0]), len(top)
    rank, tax, p_out = np.full(n, ranks, np.int8), np.full(n, -1, np.int64), np.zeros(n, np.float32)
    todo = np.ones(n, bool)
    for r in range(ranks):
        t, p, th = top[r], prob[r], theta[f"theta_{r}"]
        thr = np.where(t < len(th), th[np.minimum(t, len(th) - 1)], theta["pooled"][r])
        hit = todo & (p >= thr)
        rank[hit], tax[hit], p_out[hit] = r, t[hit], p[hit]
        todo &= ~hit
    return rank, tax, p_out


def tops(ranks: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per rank, each image's top taxon and its probability (the rank's marginal)."""
    probs = [softmax(z) for z in ranks]
    top = [p.argmax(axis=1) for p in probs]
    return top, [p[np.arange(len(p)), t] for p, t in zip(probs, top)]


def indices(head: Head, lineages, sep: str = "|") -> list[np.ndarray]:
    """Per rank, the head's index of each image's true taxon, -1 where the head cannot name it. Lineages are written
    as the head's finest labels are ("Animalia|...|Agrotis|Agrotis_segetum")."""
    out = []
    for k, names in enumerate(head.labels):
        index = {s: i for i, s in enumerate(names)}
        out.append(np.array([index.get(sep.join(s.split(sep)[:len(s.split(sep)) - k]), -1) for s in lineages]))
    return out


def backoff(ranks: list[np.ndarray], head: Head, theta: dict) -> list[dict | None]:
    """Per image {"rank", "taxon", "probability"} at the finest confident rank, or None when no rank is."""
    rank, tax, p = backoff_top(*tops(ranks), theta)
    return [None if r == len(ranks) else {"rank": head.ranks[r], "taxon": head.labels[r][t] if head.labels else int(t),
                                          "probability": float(q)} for r, t, q in zip(rank, tax, p)]


def _theta_from(p: np.ndarray, ok: np.ndarray, target: float) -> float:
    """Lowest threshold whose images at or above it are at least `target` correct; inf if none."""
    o = np.argsort(-p, kind="stable")
    prec = np.cumsum(ok[o]) / np.arange(1, len(o) + 1)
    good = np.nonzero(prec >= target)[0]
    return float(p[o][good[-1]]) if len(good) else math.inf


def calibrate(top: list[np.ndarray], prob: list[np.ndarray], true: list[np.ndarray], target: float = 0.95,
              min_n: int = 30) -> dict:
    """Thresholds from labelled validation images, rank by rank, finest first, each rank on the images not answered
    at a finer one. A taxon on top of at least `min_n` such images gets its own threshold; the others share the
    rank's pooled one. `top`, `prob`, `true`: per rank, the top taxon, its probability and the true taxon (-1 when
    the true taxon is not in the head: wrong wherever answered)."""
    out, pooled, todo = {}, [], np.ones(len(top[0]), bool)
    for r in range(len(top)):
        t_all, p_all, lab = top[r], prob[r], true[r]
        size = int(max(t_all.max(), lab.max()) + 1)
        t, p, ok = t_all[todo], p_all[todo], (t_all == lab)[todo]
        th = np.full(size, np.nan)
        cnt = np.bincount(t, minlength=size)
        order = np.argsort(t, kind="stable")
        bounds = np.searchsorted(t[order], np.arange(size + 1))
        for c in np.nonzero(cnt >= min_n)[0]:
            sl = order[bounds[c]:bounds[c + 1]]
            th[c] = _theta_from(p[sl], ok[sl], target)
        few = cnt[t] < min_n
        th_r = _theta_from(p[few], ok[few], target) if few.any() else math.inf
        th[np.isnan(th)] = th_r
        out[f"theta_{r}"] = th
        pooled.append(th_r)
        todo &= ~(todo & (p_all >= th[t_all]))
    out["pooled"] = np.array(pooled)
    out["target"], out["min_n"] = np.float64(target), np.int64(min_n)
    return out


# ------------------------------------------------------------------------------------ 5. a head of your own


def taxonomy(lineages, ranks=None, sep: str = "|"):
    """Classes and tree from lineage strings, coarsest first ("Animalia|...|Agrotis|Agrotis_segetum"), all the same
    depth. -> (ranks finest first, labels per rank, parents, targets [N, depth])."""
    parts = [s.split(sep) for s in lineages]
    depth = len(parts[0])
    if any(len(p) != depth for p in parts):
        raise ValueError("every lineage needs the same number of ranks")
    ranks = list(ranks) if ranks else [f"rank{k}" for k in range(depth)]
    labels, targets = [], []
    for k in range(depth):  # k = 0: finest
        names = [sep.join(p[:depth - k]) for p in parts]
        uniq = sorted(set(names))
        index = {s: i for i, s in enumerate(uniq)}
        labels.append(uniq)
        targets.append([index[s] for s in names])
    parents = []
    for k in range(depth - 1):
        index = {s: i for i, s in enumerate(labels[k + 1])}
        parents.append(np.array([index[s.rsplit(sep, 1)[0]] for s in labels[k]], dtype=np.int64))
    return ranks, labels, parents, np.array(targets, dtype=np.int64).T


def torch_head(head: Head):
    """A head as a trainable torch module returning logits at every rank, finest first: the same arithmetic as
    `predict.score` (checked to 1e-4). `train_head` trains one; `module.to_head()` returns it as a `Head`."""
    import torch
    import torch.nn.functional as F

    if head.magnitude_after_angle:
        raise ValueError("magnitude_after_angle heads are not supported here")

    class TorchHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            t = lambda a: torch.nn.Parameter(torch.from_numpy(np.array(a, dtype=np.float32)))
            self.hidden_weight = None if head.hidden_weight is None else t(head.hidden_weight)
            self.hidden_bias = None if head.hidden_bias is None else t(head.hidden_bias)
            self.direction, self.magnitude, self.bias = t(head.direction), t(head.magnitude), t(head.bias)
            for k, p in enumerate(head.parents):
                self.register_buffer(f"parent_{k}", torch.from_numpy(p.astype(np.int64)))
            self.sizes = list(head.sizes)
            self.scale = math.sqrt(head.direction.shape[1] - 2)

        def forward(self, x):
            if self.hidden_weight is not None:
                x = F.linear(x, self.hidden_weight, self.hidden_bias)
                if head.hidden_activation == "leaky_relu":
                    x = F.leaky_relu(x, 0.01)
            cos = F.normalize(x, dim=1) @ F.normalize(self.direction, dim=1).T
            out = [self.scale * torch.asin(torch.clamp(self.magnitude * cos, -1 + EPS, 1 - EPS)) + self.bias]
            for k, size in enumerate(self.sizes[1:]):
                idx = getattr(self, f"parent_{k}").expand(len(x), -1)
                m = torch.full((len(x), size), -torch.inf, device=x.device).scatter_reduce(
                    1, idx, out[-1].detach(), "amax")
                s = torch.zeros(len(x), size, device=x.device).scatter_add(1, idx, (out[-1] - m.gather(1, idx)).exp())
                out.append(s.log() + m)
            return out

        def to_head(self) -> Head:
            a = lambda p: None if p is None else p.detach().cpu().numpy().astype(np.float32)
            with torch.no_grad():
                direction = F.normalize(self.direction, dim=1)
            return Head(direction=a(direction), magnitude=a(self.magnitude), bias=a(self.bias),
                        parents=list(head.parents), ranks=list(head.ranks), labels=head.labels,
                        hidden_weight=a(self.hidden_weight), hidden_bias=a(self.hidden_bias),
                        magnitude_after_angle=False, hidden_activation=head.hidden_activation)

    return TorchHead()


def train_head(feats: np.ndarray, lineages, ranks=None, epochs: int = 10, batch: int = 96, lr: float = 8e-4,
               weight_decay: float = 0.01, warmup: float = 0.05, clip: float = 5.0, device: str | None = None,
               seed: int = 0, log_every: int = 1) -> Head:
    """A head of the release's own form, trained on frozen trunk features (`features(...)[:, 0]`).

    Linear hidden layer, L2 normalisation, one prototype per class with a learned magnitude and bias:
    logit = sqrt(D - 2) asin(clamp(g cos)) + b; each coarser rank the logsumexp of its children; loss the sum of
    the cross-entropies at every rank. AdamW (every parameter decayed), gradient norm clipped at `clip`, linear
    warmup over `warmup` of the steps from 1 % of `lr`, then cosine to 0 at the last step.
    """
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rank_names, labels, parents, targets = taxonomy(lineages, ranks)
    n, dim = feats.shape
    linear = torch.nn.Linear(dim, dim)   # torch's default initialisation
    init = Head(direction=torch.randn(len(labels[0]), dim).numpy(), magnitude=np.ones(len(labels[0]), np.float32),
                bias=np.zeros(len(labels[0]), np.float32), parents=parents, ranks=rank_names, labels=labels,
                hidden_weight=linear.weight.detach().numpy(), hidden_bias=linear.bias.detach().numpy(),
                hidden_activation="none")
    model = torch_head(init).to(device)
    x_all = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32))
    y_all = torch.from_numpy(targets)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total = epochs * math.ceil(n / batch)
    warm = max(1, int(warmup * total))

    def factor(step):
        if step < warm:
            return 0.01 + 0.99 * step / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        seen, loss_sum, hit = 0, 0.0, 0
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            x, y = x_all[b].to(device), y_all[b].to(device)
            out = model(x)
            loss = sum(F.cross_entropy(z, y[:, k]) for k, z in enumerate(out))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            sched.step()
            seen += len(b)
            loss_sum += float(loss.detach()) * len(b)
            hit += int((out[0].argmax(1) == y[:, 0]).sum())
        if log_every and (epoch + 1) % log_every == 0:
            print(f"epoch {epoch + 1}/{epochs}: loss {loss_sum / seen:.4f}, training top-1 {hit / seen:.4f}", flush=True)
    return model.eval().to_head()


def save_head(head: Head, path) -> None:
    """Write a head as the release writes its own: `path` (safetensors) and its labels next to it (`.json`), so
    `predict.load_head(path, path.with_suffix(".json"))` reads it back."""
    from safetensors.numpy import save_file

    path = Path(path)
    tensors = {"direction": head.direction, "magnitude": head.magnitude, "bias": head.bias,
               **{f"parent.{k}": p.astype(np.int64) for k, p in enumerate(head.parents)}}
    if head.hidden_weight is not None:
        tensors.update({"hidden.weight": head.hidden_weight, "hidden.bias": head.hidden_bias})
    meta = {"format": "mini_trainer-release-v1", "ranks": head.ranks, "sizes": head.sizes,
            "features": int(head.hidden_weight.shape[1] if head.hidden_weight is not None else head.direction.shape[1]),
            "embedding": int(head.direction.shape[1]), "magnitude_after_angle": head.magnitude_after_angle,
            "hidden_activation": head.hidden_activation,
            "formula": "logit = sqrt(D-2)*asin(clamp(g*cos, -1+1e-7, 1-1e-7)) + b; coarser rank = logsumexp of children"}
    save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, str(path),
              metadata={"mini_trainer_head": json.dumps(meta)})
    if head.labels is not None:
        path.with_suffix(".json").write_text(json.dumps({"ranks": head.ranks, "labels": head.labels}))
