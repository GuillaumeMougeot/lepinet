# Does weight interpolation keep ToL v2's accuracy and recover its generality?

**Kind:** research · **Status:** RESOLVED (2026-12-05): **no; the interpolated trunks are worse than both ends.**
5-shot species mean 26.0 / 11.1 / 17.3 at alpha 0.25 / 0.5 / 0.75, against 52.9 (DINOv3) and 78.3 (v2); NeWT
context 72.4 / 62.4 / 64.4 against 86.8 and 70.2; AwA2 agrees. The features were recomputed independently and match.
The path from DINOv3 to v2 crosses a barrier, so weight interpolation is not a v3 ingredient between 0.25 and 0.75.
The GPU leg was not sent. Closed for now by the owner (2026-12-05); alpha 0.9 (about 9 h of local CPU) not run.

## Answer (2026-12-05)

Trunk features, 5-shot nearest mean (points):

| task | alpha 0 (DINOv3) | 0.25 | 0.5 | 0.75 | 1 (v2) |
|---|---|---|---|---|---|
| plankton | 41.0 | 22.5 | 6.1 | 15.9 | 50.8 |
| insects | 20.3 | 4.2 | 2.1 | 2.5 | 90.3 |
| insects2 | 26.7 | 7.1 | 3.0 | 4.6 | 47.7 |
| camera_trap | 54.1 | 35.9 | 23.0 | 30.2 | 69.2 |
| plantnet | 80.3 | 24.9 | 10.7 | 13.9 | 95.8 |
| fungi | 31.8 | 11.2 | 7.2 | 9.1 | 87.4 |
| plantvillage | 80.2 | 42.9 | 16.5 | 28.2 | 81.7 |
| medicinal_leaf | 99.0 | 73.7 | 26.9 | 43.2 | 98.8 |
| rare_species | 43.1 | 12.1 | 3.9 | 8.3 | 82.9 |
| **mean of 9** | 52.9 | **26.0** | **11.1** | **17.3** | 78.3 |

**The measurement was checked first.** A separate script interpolated the two state dicts in memory (timm's
pretrained DINOv3 and v2's `trunk.safetensors`, not dev/129's files) and ran 16 Plankton images through the suite's
preprocessing. At alpha 0, 0.25, 0.5, 0.75 and 1 its features match the suite's stored ones (cosine 1.000000 for
every image). On those 16 images, the mean feature norm is 7.6 / 8.5 / 9.4 / 8.1 / 4.5 / 2.3 at alpha 0 / 0.25 /
0.5 / 0.75 / 0.9 / 1. The mean cosine between different images is 0.957 / 0.950 / 0.733 / 0.592 / 0.623 / 0.702.

**Predictions scored so far.**
- 2. PlantVillage at least 84 and Plankton at least 52 between the ends: **wrong**. Both fall far below both ends
  (PlantVillage 16.5 at 0.5, Plankton 6.1).
- 3. Species few-shot: at 0.75 within 1.5 of v2: **wrong** (17.3 against 78.3). Between 65 and 77 at 0.5: **wrong**
  (11.1). Below 65 at 0.25: right, but for the wrong reason (26.0, under alpha 0's 52.9).
- 1. NeWT context at least 84 / 80 / 76 at 0.25 / 0.5 / 0.75, and gestalt at least 81 at 0.5: **wrong**. NeWT
  linear probe on trunk features, alpha 0 / 0.25 / 0.5 / 0.75 / 1: context 86.8 / 72.4 / 62.4 / 64.4 / 70.2;
  gestalt 87.2 / 77.6 / 66.8 / 66.7 / 75.2; all tasks 77.2 / 63.9 / 57.8 / 59.1 / 86.6; appearance 75.9 / 61.8 /
  56.5 / 58.0 / 90.9. Only alpha 0.25 beats v2, and only on context and gestalt, while losing 22.7 points of NeWT
  overall and half of DINOv3's species few-shot.
- AwA2 (linear probe, features rescaled to a common norm, as dev/116 reports it): 40.3 / 24.9 / 32.2 at 0.25 / 0.5
  / 0.75, against v2's 63.8. The same U.
- 4 (ToL validation) will not be measured; see below.

**What it means.** The curve is U-shaped, with its floor near 0.5. That is the signature of two solutions not
linearly connected: training left DINOv3's basin. WiSE-FT's premise is a fine-tune that stays near its start.
Inference, not tested: v2's 822 M samples at lr 8e-4 moved the trunk too far for that. The prediction assumed a
smooth path, and the result rules interpolation out for v3 between 0.25 and 0.75. Only 0.75-1 is unexplored. By
the decision rule, the trunk has to be held during training instead: a lower trunk learning rate or layer-wise
decay, feature distillation to DINOv3, or a projection head.

**The GPU leg (ToL validation with v2's head) is not sent.** A trunk whose own features score 17.3 at 0.75 cannot
keep the head at 0.76 or more (inference). Measuring it would cost 1.5 B200-h to confirm a near-certain no. The
open question is 0.75-1: a CPU suite run at 0.9 costs about 9 h on 4 local cores and no GPU.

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
- 2026-12-05: suite finished for the three alphas, except its zero-shot step: it reads `heads/tol.safetensors`, and
  j2ctlos's head is `heads/main` (a dev/116 bug, not WI1's). NeWT and AwA2 were not reached; they run separately
  (`data/bioclip2_suite/wiseft_newt.log`).
