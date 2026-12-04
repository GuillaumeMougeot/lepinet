# Why does v2's linear order head trail v1's?

**Kind:** research · **Status:** RESOLVED (2026-12-02): the 1.4-point gap is one category, Vegetation (v2 reads leaves as moths), lost in
v2's training, not in its backbone (the untrained ViT-L matches v1, 0.879). Joining v2's embedding with the untrained
ViT-L's features gives 0.893, the best order head measured. Predictions written before checks 2 and 3 landed.

## The question

On Kim Bjerge's MCC24 crops, with each site held out, ToL v2 reads the 16 categories better on its own than v1 (0.815
against 0.784, mean macro F1 over LV, OH, SS), but the linear head fitted on its embedding (head (a)) scores 0.865
against v1's 0.873 (LV -2.4, OH -1.3, SS +1.1). The owner (2026-12-02): "What can you do to find it? Was the trainable
scale and bias actually a bad idea? Or something within the prediction pipeline/head. We may need to solve this for the
order classification results." Then: "Maybe start with 2 and 3."

## Like for like, checked first

- Both use dev/123's read (crop padded to a square with the border-ring mean, square read at 256 px), dev/115's folds
  and the same logistic regression. v1's per-site scores (0.885, 0.863, 0.872) are `a_padsq` in
  `data/broad_taxa/views.json`; v2's are dev/123 `build` on the final release.
- The one procedural difference: v1's C was chosen from 0.1-100, v2's from 0.01-100. Check 3 refits v1 with v2's grid.

## Checks

1. Head (a) on each model's trunk features instead of its embedding (on v1, trunk features scored 0.9 higher).
   Not run yet.
2. Head (a) on the untrained DINOv3 ConvNeXt-L and ViT-L/16, same read and folds (`dev/125`, lepinet-order-rawkim
   12488942, one B200).
3. v1 against v2 per category and per crop size (longer side in pixels), v1 refit with v2's procedure.

## Hypotheses and predictions

- **H1, backbone.** Kim's crops are small (the median longer side is well under 100 px) and are upsampled to 224 px.
  A 16-pixel-patch ViT then sees a few original pixels per patch, where a convolutional trunk keeps local texture.
  *Prediction:* untrained ConvNeXt-L scores at least 2 points above untrained ViT-L with sites held out, more than the
  0.8 gap, so the backbone explains it.
- **H2, small crops.** *Prediction:* v2 minus v1 accuracy is negative on crops under 64 px and zero or positive above
  128 px.
- **H3, a few categories.** *Prediction:* most of the deficit sits in the categories that move most between sites
  (Vegetation, Diptera Trichocera, Ephemeroptera), not across the board.
- **Not the scale and bias, directly.** J4b's per-species scale and bias sit after the embedding, so head (a) never
  sees them. They can only matter through how training shaped the embedding, which check 1 tests.

## Check 3: per category and per crop size (2026-12-02)

v1 refit with v2's procedure (C from 0.01-100; it chose 0.03, 0.03, 0.01 against 0.1 before), so the two differ only in
the embedding. Macro F1 with each site held out:

| | LV | OH | SS | mean of 3 |
|---|---|---|---|---|
| v1, refit | 0.890 | 0.868 | 0.878 | **0.879** |
| v2 | 0.861 | 0.850 | 0.883 | **0.865** |

- v1's mean rises from 0.873 to 0.879 with the lower C, so the like-for-like gap is **1.4 points**, not 0.8.
- **The gap is one category.** Per-category F1, pooled over the held-out sites: Vegetation 0.770 (v1) against 0.556
  (v2), 892 crops; every other category within 0.01 (Coleoptera +0.010 the largest). Macro F1 weights the 16 equally,
  so Vegetation alone is -0.214 / 16 = -1.34 of the -1.40 points.
- **v2 reads leaves as moths.** On the 892 true Vegetation crops, v2 says Lepidoptera Macros 300 times (v1 185) and
  Micros 99 (v1 64): recall 0.41 against 0.64; precision 0.86 against 0.97. 690 of the 892 are at LV, where recall
  falls from 0.59 to 0.31; at SS both find it (0.86, 0.88).
- **Crop size does not explain it.** Every Kim crop has a longer side of at least 64 px (median 141, quartiles 115 and
  181). Accuracy v2 minus v1: 64-96 px +0.8, 96-128 px -0.1, 128-192 px -0.1, at least 192 px -0.7 points. Overall
  accuracy 0.947 against 0.946.

Scoring the predictions so far:

- **H2 (small crops): wrong, and its premise too.** There are no crops under 64 px in Kim's set, and v2 is ahead on
  the smallest bin, behind on the largest. My "median well under 100 px" was a guess I did not check.
- **H3 (a few categories): right in kind, narrower than predicted.** One category, Vegetation, at one site, LV; not
  Diptera Trichocera (-0.004) or Ephemeroptera (0.000).
- Many moths mimic dead leaves, and v2 was trained longer on species with square-root oversampling; a model that
  learned leaf-like moths may read leaves as moths. That is a reading, not a test.

## Check 2: the untrained trunks (2026-12-02)

Kim's 125,135 crops through the untrained DINOv3 trunks (`dev/125`, lepinet-order-rawkim 12488942, 132 s on one B200),
same read, folds and procedure. Macro F1 with each site held out:

| | LV | OH | SS | mean of 3 | accuracy | Vegetation F1 |
|---|---|---|---|---|---|---|
| untrained ConvNeXt-L (v1's start) | 0.860 | 0.842 | 0.871 | 0.858 | 0.929 | 0.782 |
| v1 (tol_full) | 0.890 | 0.868 | 0.878 | **0.879** | 0.947 | 0.770 |
| untrained ViT-L/16 (v2's start) | 0.869 | 0.880 | 0.889 | **0.879** | 0.938 | **0.901** |
| v2 (final) | 0.861 | 0.850 | 0.883 | 0.865 | 0.946 | 0.556 |

- **H1 (backbone): wrong, the other way round.** Untrained ViT-L is 2.1 points above untrained ConvNeXt-L, and already
  level with trained v1.
- **v1's training added 2.1 points to its start; v2's took 1.4 from its own.** The loss is training, not the backbone.
- **Where:** v2's training lifted the insect categories over its start (Diptera Tipulidae 0.825 to 0.916, Hemiptera
  0.904 to 0.937, Lepidoptera Macros 0.960 to 0.972, overall accuracy 0.938 to 0.946) and wiped out most of
  Vegetation (0.901 to 0.556). v1's training kept Vegetation (0.782 to 0.770).
- This is the same pattern as the BioCLIP-2 suite (BS6, BS7): v2's species training removes what is not a species
  distinction (NeWT context, PlantVillage, here leaves against moths), more than v1's did. Which of the bundle's changes
  does it (length, square-root oversampling, the head without a hidden layer) cannot be told apart from these runs.
- Check 1 (trunk features against the embedding) is now secondary: the untrained trunk already shows the information
  is lost in training. A head on v2's embedding joined with the untrained ViT-L features is being fitted, the toolbox
  remedy from BS7.

## The remedy: v2's embedding joined with the untrained ViT-L (2026-12-02)

Each part L2-normalised and concatenated (2,048 dimensions), dev/123's procedure (C chosen per fold: 0.01, 0.1, 0.03):

| order head | LV | OH | SS | mean of 3 | Kim's split | accuracy | Vegetation F1 |
|---|---|---|---|---|---|---|---|
| v1 | 0.890 | 0.868 | 0.878 | 0.879 | 0.961 | 0.947 | 0.770 |
| v2 | 0.861 | 0.850 | 0.883 | 0.865 | 0.962 | 0.946 | 0.556 |
| **v2 + untrained ViT-L** | **0.896** | **0.886** | **0.898** | **0.893** | **0.973** | **0.953** | **0.914** |

- +2.9 over v2 and +1.5 over v1 with sites held out; on Kim's own split 0.973, above his published ResNet50 (0.970)
  and its retraining (0.964, BT2); site held out, his retrained recipe scored 0.870.
- Inside the 17-class rule (head times ToL over the 16): 0.889 against 0.865, LV 0.900, OH 0.853, SS 0.913. The kappa
  cut recomputed the same way (99.8th percentile of s on Kim's crops, out of fold) moves from 3.758 to 4.095.
- The trained classifier weights the two halves: v2's half carries the insect distinctions training added, the
  untrained half the leaf against moth distinction training removed (BS7's finding, on order labels).
- Using it on the ERDA crops needs the untrained ViT-L's features of every crop: a second pass over the images.

## Log

- 2026-12-02: opened; check 3 running on CPU, check 2 submitted.
- 2026-12-02: check 3 scored (H2 wrong, H3 right in kind: Vegetation at LV); check 2's features done (139 s on one B200), heads fitting on CPU.
- 2026-12-02: check 2 scored (H1 wrong: the untrained ViT-L is level with v1; v2's training cost 1.4, all Vegetation).
- 2026-12-02: joined head 0.893 (combination 0.889); RESOLVED. Check 1 not run (no longer needed to locate the loss).
