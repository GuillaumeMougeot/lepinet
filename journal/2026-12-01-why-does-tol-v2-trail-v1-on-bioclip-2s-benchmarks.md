# Why does ToL v2 trail v1 on BioCLIP-2's benchmarks?

**Kind:** research · **Status:** RESOLVED (2026-12-02): at epoch 18 the gap was the unfinished schedule; the final v2
is level with v1 on average (5-shot 77.9 against 78.0). Its remaining deficits (Plankton, PlantVillage, NeWT context)
come from training, not from the starting backbone: untrained ViT-L starts above untrained ConvNeXt-L on all three,
and v2's training adds less there or takes away more. Which of the bundle's changes causes that cannot be told apart.
Hypotheses and predictions were written before the normalising runs.

## The question

The owner, 2026-12-01: v2 at epoch 18 has more training, a better pipeline and a much higher validation species F1
than v1, so why does it trail v1 on the BioCLIP-2 suite? Compare like with like, and normalise where possible.

The dry run (`dev/116 all`, PLAN) gave, as means over the 9 species tasks and in %:

| | ToL v2 E18 | ToL v1 (tol_full) | BioCLIP-2 |
|---|---|---|---|
| 1-shot / 5-shot | 61.7 / 77.0 | 61.9 / 78.0 | 61.4 / 76.9 |
| zero-shot (head rows / text) | 53.0 | 54.8 | 53.4 |
| NeWT | 85.5 | 86.9 | 88.9 |
| AwA2, scaled | 61.8 | 64.1 | 67.6 |

## What differs between the two models

| | v1 (tol_full) | v2 E18 (bundle) |
|---|---|---|
| backbone | DINOv3 ConvNeXt-L, 198 M parameters | DINOv3 ViT-L/16, 303 M |
| images seen | 5 passes (about 0.29 G) | 18 virtual epochs x 27.4 M = 0.49 G (9 passes) |
| learning rate when read | annealed to 0 | 3.3e-4 of the 8e-4 peak, 56 % through the cosine decay (see below) |
| sampling | natural | square-root oversampling, spread order |
| head | leaky ReLU hidden layer | J4b: learned scale and bias, no activation |
| validation species macro-F1 | 0.640 (final) | 0.708 |

- Learning rate at the end of epoch 18: warm-up for 3 epochs, then a cosine decay to 0 at epoch 30. Progress is
  (18 - 3) / 27 = 0.556, so lr = 8e-4 x 0.5 x (1 + cos(pi x 0.556)) = 3.3e-4.
- v1's images seen assume 5 passes over about 57 M training rows (tol256-v1 has 63.56 M usable rows, split 90/5/5).

## Per task (5-shot, v2 E18 minus v1, points)

- **Ahead** on species identification of organisms photographed as in ToL's training set: Insects +2.4, Insects2
  +3.1, Rare Species +0.7, Fungi +0.7, PlantNet +0.5.
- **Behind** where the images or the labels are unlike ToL's training:
  - Plankton (microscope images) -7.6;
  - PlantVillage (the label is a disease, not a species) -4.3;
  - Camera Trap (night infrared, partial animals) -4.1;
  - Medicinal Leaf -0.2.
- **NeWT clusters** (head embedding): appearance -1.1, behaviour -1.4, gestalt -0.1, context -6.8, counting -6.2.
- **AwA2 attributes**, scaled: -2.3.

## Hypotheses and predictions

- **H1: unfinished schedule.** E18 is read at a high learning rate. TL10 measured how much annealing does on the
  same data: held at the peak, validation F1 stayed flat at 0.50; the decay lifted it to 0.60-0.62.
  *Prediction:* the final weights close most of the species-task gap, and the mean 5-shot of the final v2 is at or
  above v1's 78.0.
- **H2: specialisation.** Longer supervised species training pulls the trunk toward what separates species in field
  photos and away from DINOv3's general features (the "fine-tuning distorts pretrained features" effect).
  *Prediction:*
  - the final v2 still trails v1 on Plankton, PlantVillage, Camera Trap and NeWT's context and counting;
  - measured against each model's own untrained start, v2's loss on those tasks is larger than v1's.
- **H3: backbone.** A convolutional backbone may suit microscope textures and leaf lesions better than a 16-pixel-patch
  ViT. *Prediction:* untrained ConvNeXt-L scores above untrained ViT-L on Plankton and PlantVillage.
- **Not a cause of the transfer gap: validation F1.**
  - v2's higher validation F1 is partly in its head: square-root oversampling shifts the head's prior toward rare
    species (RESULTS 1a, finding 5: the cost and the gain are label shift, not representation), and J4b's learned
    scale and bias are head parameters too.
  - The suite never uses the head for few-shot: SimpleShot compares class means of the embedding, and NeWT and AwA2
    train their own linear classifiers.
  - So a higher validation F1 need not move these scores.

## Normalisation

- **Starting point.** `dev/116` now embeds the untrained DINOv3 ConvNeXt-L and ViT-L/16 (models `dinov3_cxl`,
  `dinov3_vitl`; trunk features read exactly as a ToL release reads). Each model's gain is then its score minus its
  own start's. Running on 4 CPU cores, AwA2 left out: about 9 h for the two.
- **Training state.** The final weights replace E18. The release and the suite run after gate 4.
- **Amount of training.** A matched-images comparison would need v2's epoch-10 checkpoint, which was not kept
  (checkpoints 7, 15, 23, last). If H1 and H2 leave a gap, the checkpoint_15 and checkpoint_23 trajectory is the next
  step.

## Scored: the final weights (2026-12-02)

Same suite and protocols, v2's final release (RESULTS BS5). Means over the 9 species tasks, in %:

| | v2 final | v2 E18 | v1 (tol_full) | BioCLIP-2 |
|---|---|---|---|---|
| 1-shot / 5-shot | 63.2 / 77.9 | 61.7 / 77.0 | 61.9 / 78.0 | 61.4 / 76.9 |
| zero-shot (head rows / text) | 55.5 | 53.0 | 54.8 | 53.4 |
| NeWT | 86.5 | 85.5 | 86.9 | 88.9 |
| AwA2, scaled | 63.7 | 61.8 | 64.1 | 67.6 |

- Trial spread of a nine-task mean: sqrt(sum over tasks of the per-task sd^2) / 9, from the per-task spread over
  few-shot trials. 5-shot 0.41 (v1) and 0.33 (v2 final); 1-shot 0.79 and 0.88.
- **H1 (unfinished schedule): right in substance, its threshold missed by 0.08.**
  - At 5-shot, v2 minus v1 went from -0.97 at E18 to -0.08 with the final weights: 92 % of the gap closed.
  - The prediction said "at or above 78.0"; 77.93 is below it. The difference is a fifth of the spread of a
    difference of two means (sqrt(0.41^2 + 0.33^2) = 0.53), so it is a tie, not a deficit.
  - The final v2 leads v1 at 1-shot (+1.2) and at zero-shot (+0.7).
- **H2 (specialisation), first half: right on four of five.**
  - The final v2 still trails v1 at 5-shot on Plankton (-8.3), PlantVillage (-7.2) and Camera Trap (-1.2, down from
    -4.1), and on NeWT context (69.8 against 77.6).
  - Counting no longer trails (67.2 against 66.5).
  - The annealing went the way H2 says: from E18 to the final weights v2 gained on the species tasks (Fungi +3.6,
    Rare Species +3.0, Camera Trap +2.9) and lost on PlantVillage (-3.0), whose label is a disease.
  - The second half (losses measured from each model's untrained start) waits for the untrained DINOv3 runs, as
    does H3.

## Scored: the untrained starting points (2026-12-02)

Untrained DINOv3 trunks (`dinov3_cxl`, `dinov3_vitl`), features read exactly as a ToL release reads its trunk. Like
with like, each trained model's trunk features against its own untrained trunk. Gain = trained minus untrained, 5-shot
(NeWT: linear probe accuracy), points:

| task | ConvNeXt-L untrained | v1 trained | v1 gain | ViT-L untrained | v2 final trained | v2 gain |
|---|---|---|---|---|---|---|
| mean of 9 species tasks | 51.6 | 77.5 (8 tasks) | | 52.9 | 78.3 | +25.4 |
| Insects | 11.9 | 86.7 | +74.8 | 20.3 | 90.3 | +70.0 |
| Fungi | 41.3 | 82.0 | +40.7 | 31.8 | 87.4 | +55.6 |
| Plankton | 25.4 | 59.2 | +33.8 | 41.0 | 50.8 | +9.8 |
| PlantVillage | 65.4 | 88.3 | +22.9 | 80.2 | 81.7 | +1.5 |
| Camera Trap | 58.1 | 69.0 | +10.9 | 54.1 | 69.2 | +15.1 |
| NeWT, all | 78.3 | 87.6 | +9.3 | 77.2 | 86.6 | +9.4 |
| NeWT context | 80.9 | 78.8 | -2.1 | 86.8 | 70.2 | -16.6 |
| NeWT counting | 72.3 | 66.0 | -6.3 | 69.7 | 65.5 | -4.2 |
| NeWT gestalt | 81.5 | 80.3 | -1.2 | 87.2 | 75.2 | -12.0 |

v1's trunk-feature row has no Rare Species score, so its mean covers 8 tasks; the head-embedding rows (BS2, BS5) are
the like-for-like means.

- **H3 (backbone): wrong.** Untrained ViT-L scores above untrained ConvNeXt-L on Plankton (41.0 against 25.4) and
  PlantVillage (80.2 against 65.4), at 1-shot too. The convolutional backbone does not start ahead on microscope
  textures or leaf lesions; v1 ends ahead because its training adds far more there.
- **H2 (specialisation), second half: right on three of five.** v2's training adds less than v1's on Plankton (+9.8
  against +33.8) and PlantVillage (+1.5 against +22.9), and takes away much more on NeWT context (-16.6 against -2.1;
  gestalt, not predicted, -12.0 against -1.2). It adds more on Camera Trap (+15.1 against +10.9), and loses less on
  counting (-4.2 against -6.3).
- **What the gains say.** Supervised species training is worth 70-75 points on Insects and 40-56 on Fungi over either
  untrained trunk: the species tasks are where ToL earns its place. On tasks whose label is not a species (a disease,
  a context, a gestalt), v2's training either barely adds or subtracts from a better start.
- **What this cannot say.** v2 differs from v1 in backbone, sampling (square-root oversampling), head (J4b), length
  and augmentation at once (TL13 is a bundle), so the larger specialisation cannot be put on one factor. Square-root
  oversampling is the likeliest candidate (it spends more of training on rare species, the most species-specific
  signal), but that is a hypothesis, not a measurement. The checkpoint_15 / checkpoint_23 trajectory was the next step
  only if a mean gap remained; none does, so it is not worth the CPU time.

## Follow-up (owner, 2026-12-03): does a nonlinear hidden layer shield the trunk?

Candidate 3 above: v1's head puts a hidden layer with a leaky ReLU between trunk and classifier, as a projection head
does in contrastive learning. v2's J4b head has no nonlinearity, so the trunk itself must become species-specific.
The owner approved the cheap test.

**Pair, one factor apart.** J2 ctl-os (`v2s_bu_j2ctlos_sh_s42`, hidden layer with leaky ReLU) and J4b
(`v2s_bu_j4b_sh_s42`, the leaky ReLU removed). Both are EfficientNetV2-S BU models on Global Lepidoptera shards,
trained with sqrt oversampling. Exported by mt with mt_release; verified on 300 Flemming crops (fp32 ONNX top-1
agreement 1.0 at every rank). Scored with dev/116 on CPU: few-shot and NeWT, on trunk features (`feat`) and on the
head embedding (`emb`).

**Prediction (written 2026-12-03, before embedding).**
- Supported if J2's trunk features beat J4b's by at least 2 points on the mean of the non-species tasks (NeWT context,
  NeWT gestalt, PlantVillage 5-shot, Plankton 5-shot), with the species tasks within 1 point.
- Rejected if that mean is within 1 point.
- My expectation: rejected or weak (0-2 points).
  - J4f found the learned head's damage already in the pooled trunk feature, in either head form.
  - A leaky ReLU with a small slope sits after a 1280-wide linear layer, which is a weak bottleneck next to a
    contrastive projection head.
  - Both models also start from ImageNet weights and see only Lepidoptera, so the non-species tasks may move little
    either way.

**Result (2026-12-03, RESULTS BS8; `data/bioclip2_suite/fewshot.csv`, `newt_j2j4b.log`).** Trunk features (`feat`),
J2 ctl-os minus J4b, 5-shot accuracy, mean of 3 sampled runs per task (`--runs 3`, as in BS5):

| task | J2 ctl-os | J4b | J2 - J4b |
|---|---|---|---|
| PlantVillage | 73.6 | 68.2 | +5.4 |
| Plankton | 47.5 | 42.7 | +4.8 |
| medicinal leaf | 89.2 | 79.7 | +9.5 |
| camera trap | 32.2 | 28.0 | +4.2 |
| rare species | 31.6 | 29.9 | +1.7 |
| insects / insects 2 | 59.8 / 26.3 | 59.1 / 25.4 | +0.7 / +0.9 |
| PlantNet / fungi | 29.1 / 22.3 | 29.3 / 22.4 | -0.2 / 0.0 |
| mean of the 9 | 45.7 | 42.7 | +3.0 |
| NeWT (context / gestalt) | 76.5 (67.5 / 81.7) | 75.9 (68.2 / 81.5) | +0.6 (-0.7 / +0.2) |

The head embedding (`emb`) gives the same picture (9-task mean +3.0, NeWT +0.5).

Scoring. The non-species mean (NeWT context, NeWT gestalt, PlantVillage 5-shot, Plankton 5-shot) is 67.6 against
65.1, +2.4, over the 2-point bar. But the other seven few-shot tasks move by +2.4 too, so the second condition (species
tasks within 1) fails. Neither outcome as written: **the hidden layer keeps the trunk better for nearest-mean few-shot
in general, not for non-species features in particular**, and the linear-probe benchmark NeWT barely moves; its context
cluster, v2's largest deficit, goes the other way. My expectation (0-2 points) was too low.

What it means:
- Removing the leaky ReLU (J4b) bought 0.7-2.4 points of species F1 on Lepidoptera (J4) and cost about 3 points of
  few-shot transfer on V2-S. v2 carries J4b's head, so part of v2's few-shot deficit on Plankton and PlantVillage
  could be this; its NeWT context deficit is not explained by it.
- One seed per arm. The sd over the 3 sampled runs is 0.3-2.8 per task, but training seed-to-seed variation of the transfer is
  unmeasured, so +3.0 is one draw. The largest single move (medicinal leaf +9.5) also has the largest trial sd (1.7-2.8).
- For v3: a nonlinear projection head is a cheap candidate for preserving the trunk's generality, beside distillation
  and weight interpolation. It would have to be tested on the ToL model itself, where its species cost is unknown.

## Log

- 2026-12-01: opened; untrained-backbone runs started (`data/bioclip2_suite/raw_dinov3.log`).
- 2026-12-02: the final weights scored (H1, H2's first half); untrained-backbone runs resumed after it.
- 2026-12-02: untrained backbones scored (H2's second half, H3); RESOLVED.
- 2026-12-03: follow-up on the hidden layer (owner): J2 ctl-os against J4b scored (BS8).
