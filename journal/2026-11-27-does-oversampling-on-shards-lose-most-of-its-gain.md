# Does oversampling on mini_trainer's shards lose most of its gain?

**Kind:** research · **Status:** RESOLVED (2026-11-27): no. The 1.5-point gap was a scoring convention, not training: scored alike on the same 629,742 images, V0BU 0.9132, J2 ctl-os 0.9103, J4b 0.9152. The shard order is a real but small cost: spreading the copies gains +0.25 (Y1, Y2) at no speed cost · **Opened:** 2026-11-27

## The question

Square-root oversampling is worth +2.3 to +2.6 points of test-fold species macro-F1 in lepinet's code, and +0.85 in
mini_trainer's shard loader. Is the shard loader's version of oversampling weaker, and is that why J4b (0.9030) sits
0.8 below V0BU (0.9107)?

## Why it matters now

The ToL bundle (bundle-s1 12482773, launched 2026-11-27 13:03) samples with `class_sampling_power: 0.5` from the
shards. The owner spotted that J4b scores below lepinet's best, after I had attributed the gap to "a different
schedule". That was wrong, and I had not checked it: V0BU's `one_cycle` is a warm-up of 0.5 epoch from lr/100, then
cosine to 0 at lr 1e-3, which is the J testbed's schedule (`warmup_epochs: 0.5`, `start_factor: 0.01`,
`min_factor: 0`). The optimiser is not a difference either: on EfficientNetV2-S, Muon updates no tensor, so both are
AdamW (docs/design-decisions.md). The owner asked to stop the bundle if I agreed, and I did; mt stopped it about an
hour into segment 1, before it had used much GPU time.

## The numbers

Test fold, species macro-F1, EfficientNetV2-S BU, 5 epochs at 256 px:

| code and loader | no oversampling | sqrt oversampling | gain |
|---|---|---|---|
| lepinet (fastai, staged images) | 0.8887 (ladder, 12,041 species, with floor) | 0.9148 (same set); V0BU 0.9107 (12,632, no floor) | +2.6 |
| mini_trainer, staged images | 0.8877 (BU cross-entropy, 12,632) | not run | |
| mini_trainer, shards | 0.8880 (shard control), 0.8876 (J1 learned) | 0.8961 (J2 ctl-os) | +0.85 |

Without oversampling the two codes agree to 0.1 point. With it they differ by 1.5 points, 15 times the seed range
(0.8866-0.8877). So the difference sits in something that interacts with oversampling.

## Differences between V0BU and the J testbed

Known before mt's check:
- **Order of the draws.** lepinet draws per-row weights with replacement over the whole epoch, so the copies of a
  rare image are spread across it. The shard loader draws per shard: `shard_draws` returns the shard's draws sorted
  (repeats adjacent), and each loader worker mixes its stream only in a 2,048-sample buffer
  (`mini_trainer/data/shards.py`). At sqrt sampling an image of a species with 10 to 50 training images is drawn
  about 4 to 8 times per pass, so its copies should arrive within a few thousand steps of each other, out of
  about 78,000 in an epoch.
- **The augmentation code:** fastai's transforms against mini_trainer's, nominally the same settings.
- **Image source:** staged JPEGs against shards (equal without oversampling: 0.8880 against 0.8877).

mt's full comparison (2026-11-27, `plans/sampler/README.md` on feature/lepinet-integration):
- **Gradient clipping is not a difference.** I had written that the J config sets none. mini_trainer clips at norm 5 by
  default, as V0BU does.
- **Precision differs.** fastai runs the head in fp16 autocast; mini_trainer keeps it in fp32.
- **Otherwise equal:** optimiser, schedule, batch, epochs, loss, dropout, the row initialisation, and the folds.
- Precision, the augmentation code and the image source also differ at power 0, where the two codes agree. So the
  draw order is the one known difference that only acts under oversampling.

mt also suggested that V0BU's head is the frozen one, because lepinet builds `g = 1` and `b = 0` with gradients off.
That is the definition, not what was trained. fastai's optimiser setup trains every parameter (found 2026-11-03).
The saved 0.9148 model shows it (`data/global/models/20260716-154156-...`, read with `weights_only`): species scale
1.60 / 1.85 / 2.54 (minimum / median / maximum), bias -0.89 / -0.29 / 0.17. V0BU went through the same fastai path,
so its head is the learned one with the leaky ReLU, J2 ctl-os's head. mt confirmed it on V0BU's own weights (UCloud,
read only): scale 1.43 / 1.57 / 2.15, bias -2.49 / -0.30 / 0.12.

## Hypothesis and predictions (before any measurement)

The shard loader clusters each rare image's copies in time, which makes oversampling act more like loss
reweighting than like resampling. The project has found reweighting weaker before (logit adjustment and balanced
softmax lost to oversampling).

1. **CPU (mt, on J2's epoch-0 plan):** for images drawn two or more times, the median spread between copies is
   under 5 % of the epoch's steps. Under a uniform shuffle of the same draws it would be about a third of the epoch.
2. **GPU, if the owner approves:** J4b's config with only the draw order changed to an epoch-wide spread scores
   0.910-0.918 (J4b 0.9030), with most of the gain under 100 images. A gain under 0.3 points rules out the order,
   and gradient clipping and the augmentation code come next.

## Prediction 1, measured (mt, CPU, `plans/sampler/spread.py`)

J2's exact epoch-0 plan: 5,063,857 draws from 379 shards, power 0.5, batch 64, 44 workers, buffer 2,048, and 79,112
global steps. Reads were stubbed to row ids, and workers were interleaved as the DataLoader does. 1.28 M images are
drawn twice or more (3.41 M copies, at most 15).

| measure | shard loader | uniform shuffle of the same draws |
|---|---|---|
| steps from an image's first copy to its last, median / p90 | 1,364 / 3,828 | 32,332 / 61,971 |
| steps between consecutive copies, median / p90 | 660 / 2,596 | 15,782 / 44,667 |
| copies sharing a batch with another copy | 2.5 % | 0.002 % |
| batches holding a duplicate image | 49 % | 0.05 % |

The copies land within 1.7 % of the epoch (p90 4.8 %) instead of about 41 %: **prediction 1 right.** Whether this
costs accuracy is prediction 2, which needs a GPU run.

## Proposed test (not submitted; the owner decides)

A new opt-in loader option, the default unchanged: one global permutation of the epoch's draws, with each worker
reading its slice. Before any GPU run: unit tests, `spread.py` showing a near-uniform spread, and a throughput check,
since each worker then reads sparse rows from every shard.
1. **J4b + spread:** the bundle's head, one factor against J4b (0.9030).
2. **J2 ctl-os + spread:** V0BU's head, one factor against ctl-os (0.8961). It says whether the order closes the
   whole gap to V0BU (0.9107).

Each costs 1 B200 for about 5.2 h (training and evaluation).

**Built (mt, mini_trainer f1e2a51, local):** `dataloader_builder_kwargs.shard_draw_order: spread`.
- **What it does:** the same draws, put in one uniform permutation of the epoch. Each worker reads its part in rounds
  of 32 k samples, grouped by shard within a round.
- **Why rounds:** grouping a worker's whole part by shard made copies adjacent again.
- **Tests:** the suite passes (1,047 tests).
- **Spread on J2's plan:** median first-to-last span 32,368 steps (uniform 32,323). Batches with a duplicate 0.34 %
  (uniform 0.07 %).
- **Reads per epoch:**
  - Bytes fetched: 1.03 times the bytes used (shard order 1.01).
  - Reads: 4.93 M single-sample reads (shard order 24 k large ones).
  - Index loads: 1,516 per worker (shard order 10).
  - mt estimates each worker's time rises 5-12 %. Whether that slows training depends on the workers' slack, which
    only a job shows.

**Submitted (2026-11-27):** y1 12483071 and y2 12483072; both setups confirmed the option was installed.
- **Throughput, measured:** Y1 1,565 img/s against J4b's 1,461 over the same stretch (2-11 % of the run). GPU use was
  77 % against 73 %. Y2: 1,593 against ctl-os's 1,514 (2-9.5 % of the run), GPU 79 % against 75 %. The spread order
  does not slow training on this setup. Y2's training batches at 9.5 %: loss 2.27, accuracy 70.5 % (ctl-os 1.69,
  79.7 %).
- **Validation after epoch 1 of 5:** top-1 accuracy and loss on the validation fold.
  - Y1 81.1 % / 1.23 (J4b 79.7 % / 1.29); Y2 81.2 % / 1.23 (ctl-os 78.8 % / 1.33).
  - Training batches score lower and validation higher: what the hypothesis expects.
  - Indicative only. Top-1 weights common species, and the test is species macro-F1 at the end.
- **Validation after epoch 3:** Y1 90.6 % / 0.702 (J4b 89.1 % / 0.735); Y2 88.3 % / 0.766 (ctl-os 88.8 % / 0.828).
  Y2's lead in top-1 has gone, though its loss is still lower.
- **Training batches, by the same point:** Y1 loss 2.08 and accuracy 75.2 %, against J4b's 1.56 and 80.0 %.
  - Fits the hypothesis: J4b's batches often held a recent copy of the same image, so the model saw images it had
    just learned.
  - Not a test result.

## Result (2026-11-27): the gap was the scoring convention

**Y, test fold, species macro-F1 over the 12,041 labelled species, zero threshold, paired species bootstrap:**

| | spread | parent | gain [95 % CI] | under 100 images |
|---|---|---|---|---|
| Y1 vs J4b | 0.9178 | 0.9152 | +0.25 [+0.18, +0.33] | +0.33 [+0.15, +0.53] |
| Y2 vs ctl-os | 0.9127 | 0.9103 | +0.24 [+0.17, +0.32] | +0.30 [+0.09, +0.50] |

- **Every bin gains:** +0.14 to +0.35.
- **Open set is unchanged:** max logit and k-NN AUROC within 0.005. Y2's max cosine is +0.012.
- **Geometry is unchanged:** predicted-row cosine Y1 +0.703 (J4b +0.699), Y2 -0.521 (ctl-os -0.540).
- **Traps** (north Europe, tta3bm, line 1, calibrated / zero threshold; mt `y_trap_cal.py`):
  - probe: Y1 .666 / .417 (J4b .660 / .406), Y2 .635 / .388 (ctl-os .630 / .387).
  - probe-HO, calibrated: Y1 .523 (J4b .556), Y2 .486 (ctl-os .472). probe-HO's split sd is 0.02-0.03, so these are
    inside noise.
  - With rule c: Y1 .510 (J4b .513).
- **Calibration error** (debiased L2; test fold / trap vocabulary / trap list):
  - Y1 .042 / .116 / .076 (J4b .045 / .118 / .073).
  - Y2 .048 / .048 / .027 (ctl-os .057 / .062 / .034). Y2's trap-vocabulary gain is one arm.
- **Prediction 2 is wrong:** the gain is +0.25, not the predicted 0.7-1.5.
- **Y cost:** about 9.6 B200-h.

**Why the gap was not real.** mt found it: the J runs' headline score (E3 "line 1") is not the score V0BU was
given.
- **Line 1:** averages per-species F1 over the labelled species plus every class predicted but never a label, each
  of those at F1 0.
- **Why the J test fold has such classes:** its 629,742 images cover 12,041 species. The J vocabulary also holds
  the 591 species added by dropping the floor, and those have no images in that fold.
- **V0BU's 0.9107:** scored on 632,913 images whose labels cover its whole vocabulary of 12,632 species, so it has
  no such classes.
- **Why it acted only with oversampling:** sqrt oversampling pushes predictions toward those small added species.

The calculation is the macro over labelled species, and line 1 = macro x labelled / (labelled + predicted-only).
Recomputed from each run's saved predictions on the same 629,742 images:

| run | macro, 12,041 labelled | predicted-only classes | line 1 |
|---|---|---|---|
| shard control (no oversampling) | 0.8938 | 78 | 0.8880 |
| J2 ctl-os | 0.9103 | 190 | 0.8961 |
| **V0BU** (its predictions restricted to these images) | **0.9132** | 202 | 0.8981 |
| Y2 | 0.9127 | 193 | 0.8983 |
| J4b | 0.9152 | 163 | 0.9030 |
| Y1 | 0.9178 | 189 | 0.9036 |

**What the comparison shows, scored alike:**
- **V0BU against ctl-os:** 0.3 points apart, not 1.5.
- **Spreading the copies:** Y2 matches V0BU.
- **J4b:** above V0BU, by +0.20 in the labelled macro and +0.49 on line 1.
- **The shard control:** the labelled macro shows its true oversampling gain, +1.65 against the +0.85 measured on
  line 1.

**My mistake.** On 2026-11-27 I compared J4b's line 1 with V0BU's 0.9107 as if both were on one test fold, and
named the schedule as the cause without checking. The project's most frequent error, in CLAUDE.md section 4: check
that both numbers mean the same thing. It cost the bundle's first hour, about 4 B200-h, and Y's 11 B200-h. Y still
paid for itself: the spread order is a free +0.25.

## What it changes

- **The J results stand:** every arm used the same loader and the same scorer.
- **The bundle can restart as decided.** The spread order is a measured +0.25 at no cost here. The ToL shards are
  many more, so its read pattern needs the bundle's own speed check first. The owner decides.
- **Line 1 against older numbers:** compare it with V0, VL or lepinet's numbers only after the same recomputation.

## What it would have changed

If prediction 2 holds, every shard run with oversampling since J2 has been under-sampling its tail in effect:
J2-J4, TL11 (4), the bank specialists' Lepidoptera pairs, and the bundle as launched. The J comparisons are
internally fair, since every arm shared the loader. The bundle would restart with the fixed loader.
