# Does weight interpolation keep ToL v2's accuracy and recover its generality?

**Kind:** research · **Status:** OPEN (2026-12-04): trunks built and checked; BioCLIP-2 suite running on CPU; the
ToL validation curve needs a GPU job (mt).

## The question

ToL v2's training cost its starting trunk's general features: against the untrained DINOv3 ViT-L/16, NeWT context
-16.6 and gestalt -12.0 points, PlantVillage +1.5 and Plankton +9.8 only, while species few-shot gained +25.4
(`2026-12-01-why-does-tol-v2-trail-v1-on-bioclip-2s-benchmarks.md`). The owner asked (2026-12-02) whether v3 could
adapt the backbone more gently and whether there is a cheap way to explore that. The cheapest probe needs no training:
interpolate the weights (WiSE-FT, Wortsman et al. 2022),

    theta(alpha) = (1 - alpha) * theta_DINOv3 + alpha * theta_v2,

valid because v2 started from that exact checkpoint. Owner GO 2026-12-04. If some alpha keeps v2's ToL accuracy and
recovers the lost features, v3 can mix weights after training; if not, the curve says how strongly a training-time
constraint (feature distillation, a nonlinear projection head, BS8) would have to hold the trunk.

## Method

- `dev/129_weight_interpolation.py build` writes one release folder per alpha under `/data/au761367/lepinet/wiseft/`
  (a025, a050, a075): the interpolated `trunk.safetensors` (all 318 tensors, every one changed by training, no
  non-float tensor), v2's own head hard-linked, v2's `predict.py`. `check` confirms every tensor equals the formula
  and that alpha 0 and 1 reproduce the two ends exactly.
- The suite (`dev/116 all`) reads these folders through the release's torch trunk (no ONNX): checked on 16 Plankton
  images of v2 final, torch against the stored ONNX features, cosine at least 0.9999999, largest difference 3.8e-6.
- Scores: trunk features (`feat`), 5-shot nearest mean over 9 species tasks; NeWT linear probe.
- The ToL side (GPU, mt): v2's own head on each interpolated trunk over the validation set v2 logged during training,
  alpha 0.25, 0.5, 0.75, 0.9, and alpha 1 as the reproduction check (species macro-F1 0.781 at virtual epoch 30).
- Cost: CPU, 4 cores, about 9 h per alpha (27 h); GPU about 1.5 B200-h.

## Prediction, written before any result

The ends (trunk features; 5-shot, NeWT linear probe; points):

| | untrained ViT-L (alpha 0) | v2 final (alpha 1) |
|---|---|---|
| mean of 9 species tasks | 52.9 | 78.3 |
| Plankton | 41.0 | 50.8 |
| PlantVillage | 80.2 | 81.7 |
| NeWT, all | 77.2 | 86.6 |
| NeWT context | 86.8 | 70.2 |
| NeWT gestalt | 87.2 | 75.2 |
| ToL validation species macro-F1 | (no head) | 0.781 |

1. NeWT context rises as alpha falls: at least 76 at alpha 0.75, at least 80 at 0.5 (half the loss recovered), at
   least 84 at 0.25. Gestalt the same way, at least 81 at 0.5.
2. PlantVillage and Plankton peak between the ends: PlantVillage at least 84 at 0.5 or 0.75 (2 points above both
   ends), Plankton at least 52.
3. Species few-shot mean: at 0.75 within 1.5 of v2 (at least 76.8); at 0.5 between 65 and 77; at 0.25 below 65.
   NeWT all at 0.75 at least v2's 86.6.
4. ToL validation with v2's own head: 0.70-0.78 at 0.75, 0.30-0.65 at 0.5, below 0.15 at 0.25. Training moved the
   weights far (822 M samples at lr 8e-4), and the head was fitted to the end point only.

Decision rule: interpolation is a usable v3 ingredient if one alpha keeps ToL validation species macro-F1 at 0.76 or
more (within 2 points) and recovers at least half the NeWT context loss (78.5 or more). If the alpha that recovers
context costs more than 5 points of ToL validation, the trunk has to be held during training instead.

What it cannot say: the ToL score uses the head fitted to alpha 1. A head refitted on an interpolated trunk could do
better at alpha 0.5; that is worth testing only if the suite side is promising.

## Log

- 2026-12-04: opened; trunks built and checked (`data/bioclip2_suite/wiseft_build.log`); suite started for a050,
  a075, a025 (`data/bioclip2_suite/wiseft_suite.log`).
