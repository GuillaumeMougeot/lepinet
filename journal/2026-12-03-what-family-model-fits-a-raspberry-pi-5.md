# What family-level model fits a Raspberry Pi 5?

**Kind:** subproject · **Status:** OPEN (2026-12-06): **PF2 (PF1 fine-tuned on 370 k AMI trap crops labelled by
v2) closes most of PF1's trap gap.** Family acc1 on Flemming's trap crops, one padded view: PF1 0.806, PF2 0.922,
v2 0.951 (predicted 0.87-0.92). Kim's 16 categories through a fixed family map, mean macro-F1 over 3 sites: PF2
0.846, v2 + matrix 0.815, the joined head 0.893. On ToL's test fold PF2 loses 1.8 points to PF1 (82.6 vs 84.4,
v2 96.5; predicted at most 1). A head on its frozen family scores, trained on Kim's labels (PK1), lifts Kim's 16 to 0.889. Released 2026-12-07 as gmougeot/family-effnetv2s-v1. Pi load: about 6,000 crops on a peak night, 4.8 s per crop.

## Contents

- The question
- First answer (2026-12-02, in chat)
- Cost of a labels-only family run, 4 B200, compiled, 5 epochs (2026-12-03, estimate)
- Reframed (owner, 2026-12-04): v2's config on EfficientNetV2-S, family level
- Decided (owner, 2026-12-04): PF1
- Pi 5 latency kit (2026-12-04)
- PF1 smoke (pf1-smoke 12492684, 2026-12-04): stopped by the stop rule
- Speed diagnosis (owner, 2026-12-04: "diagnose the speed problem")
- PF2: PF1 fine-tuned on AMI trap crops labelled by v2 (owner GO 2026-12-06)
- The Pi's load (owner, 2026-12-04)

## The question

The owner (2026-12-02): "I would like to have an order model to run on the raspberrypi. so a light weight version of
our tree of life model that would predict at family level. please all our lessons learned from generating our
exported model for lepinet. now, with all our recent finding, what model would you choose for that, what training
plan would you go for and how much would it cost?" The Pi is a Raspberry Pi 5 (owner, 2026-12-03). Then: "Before any
decision: can you estimate the cost of training a torch.compile run on tol shards with an efficientnetv2s and m with
the largest possible batch size with 4 gpus, 5 epochs, family level only?"

## First answer (2026-12-02, in chat)

- Model: a CNN student, EfficientNetV2-B2 by default (B0 if the Pi is slow), with ToL's ranks kingdom to family
  (5,039 families), Kim's 16 categories plus Other, and recalibrated back-off thresholds.
- Lessons carried over from the lepinet export: preprocessing inside the graph from uint8 with the same square read;
  the classification head dominates a small model's size; int8 cost 0.6 points, and native ONNX Runtime runs int8
  (the QDQ failure was ONNX Runtime Web only); keep the cosine head in fp32; distil at T about 1, not 3-4; check ONNX
  against PyTorch on real images.
- Plan: Pi latency of the candidates first (free), a distillation pilot from ToL v2 with a labels-only control
  (~20 B200-h), then the full run (~40-45 B200-h).

## Cost of a labels-only family run, 4 B200, compiled, 5 epochs (2026-12-03, estimate)

Data: tol256 train, 54.8 M images per pass (mt bundle README), so 5 epochs = 274 M samples; 224 px crop of the 256 px
read (ToL's fixed size). Wall = 274 M / (4 x r x 0.90) + overhead; B200-h = 4 x wall. r = img/s on one B200; 0.90 =
measured 4-GPU DDP efficiency of compiled ViT-L (1,230 per rank on 4 against 1,368 on 1, mt speed README).

| | V2-S | V2-M |
|---|---|---|
| r, img/s per B200 | ~4,200 (3,700-4,800) | ~2,100 (1,600-2,700) |
| 4 B200 | ~15,100 | ~7,600 |
| training steps | 5.0 h | 10.1 h |
| eval, compile, setup | ~0.5 h | ~0.6 h |
| cost | **~22 B200-h (20-25)** | **~43 B200-h (34-55)** |
| largest batch per B200 (memory) | ~2,000 | ~1,000 |

Where r comes from:
- V2-S measured (mt speed tests, one B200, global_lepi shards, 256 px input, fp16, channels_last, eager): batch 256
  2,820-2,850 img/s, GPU-bound; batch 64 1,620 (launch-bound), compiled with CUDA graphs 2,209. Scaled to 224 px by
  FLOPs: (224/256)^2 = 0.766, so 2,830 / 0.766 = 3,700. The compile gain on a GPU-bound convolutional step is not
  measured: assumed x1.0-1.3.
- V2-M not measured: 1.88 x V2-S's FLOPs at equal size (torchvision: 24.6 GFLOP at 480 px against 8.4 at 384,
  rescaled), and deeper (57 blocks against 40); taken as V2-S / 2.0 (1.8-2.3).
- Memory: V2-S at batch 256 and 256 px reserved 26.9 GiB, so ~0.08 GiB per image at 224 px, ~2,000 in ~170 GiB;
  V2-M about twice per image.

Risks:
- Loader. V2-S needs ~15,000 decoded, augmented images/s from about 176 workers (the 4-B200 node's cgroup is 192
  CPUs), ~86 per worker. The nearest measurement: tl16-emb read ~3,900 img/s from 44 workers on global_lepi without
  augmentation, at least 89 per worker (larger images, possibly GPU-bound). V2-S may be loader-bound: at 10,000 img/s
  it costs ~32 B200-h. V2-M needs half the rate.
- Batch. Speed stops growing past a few hundred per GPU (batch 64 to 256 gave x1.75 and was GPU-bound at 256). The
  largest batch (global ~8,000, ~34,000 steps) buys a few percent of speed and risks accuracy in 5 epochs; 512 per GPU
  (global 2,048, ~134,000 steps) is the safer choice.

## Reframed (owner, 2026-12-04): v2's config on EfficientNetV2-S, family level

The owner: the largest batch was meant as the fastest configuration, so that a model trains in a day. "With the exact
same config as v2, but with the following changes: 1. efficientnetv2-s 2. training at family level, and only families
that can be seen on a trap (remove small stuff like viruses and bacteria and aquatic only specimens, but keep things
like vegetations, snails, rat, cats, deers even etc, only remove families that are completely impossible to see on the
trap camera). 3. any training adjustments that can be done to maximize speed leverage because we switched to a smaller
model."

**v2's config** (mt `plans/bundle/setup-bsp4-run.sh`): tol256, 30 virtual epochs of half a pass (15 passes), 4 B200 x
192 = 768, lr 8e-4 with 3 warmup epochs then cosine, MuonAuxAdamW (head on AdamW), weight decay 0.01, fp16,
channels_last, read 256 / crop 224, sqrt oversampling with the spread order, J4b's head (learned scale and bias, no
activation), 7 ranks with equal loss weights, validation every virtual epoch, uncompiled, 32 loader workers per rank.
Muon in mini_trainer takes only 2-D weights (`muon.py`: `p.ndim == 2`); EfficientNetV2-S is convolutions, so the same
optimizer setting is AdamW in practice and costs nothing extra.

**Trap-visible families** (`dev/127_trap_families.py`, draft rule, not yet approved). Of 5,039 families and 54.82 M
training images:

| verdict | families | images | share |
|---|---|---|---|
| keep | 3,026 | 51.12 M | 93.3 % |
| remove | 1,979 | 3.47 M | 6.3 % |
| borderline (owner) | 34 | 0.22 M | 0.4 % |

Removed: bacteria, viruses, Chromista, Protozoa other than slime moulds, red and green algae, stoneworts, seagrasses,
fossil taxa, Cnidaria, echinoderms, sponges, tardigrades and the other wholly aquatic or microscopic phyla,
polychaetes, aquatic flatworms, bivalves, cephalopods, chitons, marine and freshwater snails, aquatic crustaceans,
fishes, tunicates, whales and sirenians. Largest removed groups: ray-finned fishes 1.19 M, marine snails 0.64 M,
bivalves 0.29 M, crustaceans 0.22 M. Kept: all vascular plants, mosses, fungi, insects, arachnids, myriapods, land
snails and slugs, land planarians, earthworms, woodlice, land and hermit crabs, sand hoppers, amphibians, reptiles,
birds, mammals. Borderline: seals, sea lions, walrus, penguins, sea turtles, crayfish, ghost, shore and Sesarmid crabs,
freshwater snails, slime moulds. Removing families is a vocabulary choice applied to every split; the test fold is
then the kept families' test rows, scored in full, and the removed families' test rows can serve as an open-set check.

**Speed adjustments for the smaller model** (numerics-neutral unless marked):
- torch.compile with CUDA graphs and a compiled optimizer step: x1.23 on V2-S at batch 64 (mt speed tests), and
  equal accuracy on V2-S seeds 43 and 44 (RESULTS VA).
- 44 loader workers per rank instead of v2's cap of 32 (192 CPUs on the 4-B200 node): 1.37 x the decode capacity.
- Validation every 5 virtual epochs instead of every one: about 1.3 h less.
- The family head (1280 x about 3,060) replaces 190,199 species outputs, which on V2-S would add about 7 % compute.
- Batch: keep 192 per GPU (v2's optimisation unchanged) unless the smoke shows batch 512 is more than about 15 %
  faster when compiled; then lr scaled by sqrt(512/192) = 1.63. Changes the optimisation, so not by default.
- Not proposed: fewer passes or a smaller input (they change the config; ToL stays at 256/224), GPU JPEG decoding
  (only if the loader proves the limit).

**Cost.** Samples = 15 passes x 51.12 M = 767 M. Throughput r = 4,200 img/s per B200 (3,700-4,800; projected as
above), x 4 x 0.90 = 15,100 img/s. Training 767 M / 15,100 = 14.1 h (12.3-16.0) + about 1.4 h of compile, phase
starts, 6 validations and setup = 15.5 h wall (13.7-17.4), **about 62 B200-h (55-70)**. Loader-bound at 10,000 img/s:
22.7 h, about 91 B200-h. With 8 B200 the B200-hours are the same and the wall time about half, after waiting for a
whole node. Before it: mt's code for a family leaf read from the 7-rank shards and for dropping removed families
(the shard loader raises on labels outside the class list), and one 4-GPU smoke that also measures speed with the real
loader (about 2 B200-h, replacing the 1-GPU check). After it: scoring and ONNX export, about 1-2 B200-h. Total about
65 B200-h (59-74; about 95 if loader-bound).

## Decided (owner, 2026-12-04): PF1

The owner's answer: "includes the borderline families. reduce the number of epochs to 5 instead of 15 (like v1 which
was good already). good catch for the optimizer, like go with AdamW. fit the scheduler to 5 epochs. I guess
efficientnet might also need less warmup, but your call." The Pi 5 has no AI accelerator. Weight interpolation and the
COL XR re-score approved too (their own entries).

- **Families:** keep + borderline, 3,060 families; the 1,979 removed are dropped from every split. mt's count on the
  shards: 51,345,773 train rows (93.7 % of 54,818,719); the kept tree has 544 orders, 151 classes, 18 phyla and 4
  kingdoms.
- **Length:** 5 epochs of one pass over the kept rows each, 66,856 steps per epoch at 768, like tol-full (v1, 5
  passes).
- **Optimizer:** torch.optim.AdamW, lr 8e-4, weight decay 0.01, as v2's groups.
- **Warmup (my call): 0.25 epoch**, 5 % of training, about 16.7 k steps and 12.8 M images, from a start factor of
  0.01, then cosine to 0 at the end of epoch 5. v2 and our own V2-S recipe both warmed for 10 % of training (3 of 30
  virtual epochs; 0.5 of 5 epochs). Warmup protects the pretrained trunk from the new head's early gradients and lets
  AdamW's second moments settle; both take a number of steps, not a share of training. 16.7 k steps is still 5 times
  the images our V2-S recipe warmed on (0.5 x 5.06 M = 2.5 M) and over 400 times AdamW's second-moment horizon
  (1 / (1 - 0.999) = 1,000 steps, about 40 for the bias-corrected estimate to settle).
- **Batch:** 192 per GPU, as v2. At 5 epochs the run takes about 5.6 h, so a larger batch would save under an hour and
  change the optimisation.
- **Speed:** compiled (CUDA graphs, compiled optimizer step), 44 loader workers per rank.

**Cost.** Samples = 5 x 51,345,773 = 256.7 M. At 4 x 4,200 x 0.90 = 15,100 img/s, training 4.7 h (4.1-5.4) + about
0.85 h (compile, 5 epoch starts, 5 validations, setup) = **5.6 h wall, about 22 B200-h (20-25)**. Loader-bound at
10,000 img/s: 8.0 h, 32 B200-h. Smoke about 2 B200-h before; test prediction and export inside the same job. Stop
rule: below 11,000 img/s measured on 4 GPUs (above 32 B200-h projected), stop and report.

**mt's code** (opt-in, defaults unchanged): `shard_label_columns` picks the shards' label columns by name (the loader
read spec rank i from manifest column i, species first); `drop_unknown_classes` now applies to shards by the leaf
label (train draws only kept rows, epoch = kept rows; val and test read only kept rows; a guard raises if a dropped
row reaches a batch); the class spec is the 5-rank subset of tol's, kept families and their ancestors. Test: every one
of the 3.05 M test rows predicted, then split by verdict into the kept rows (scored in full at every rank) and the
removed rows (an open-set set).

**Prediction, written before the run.** Against ToL v2's own head on the same kept test rows, family level:
- top-1 accuracy 2-5 points below v2's (v2 is a ViT-L at 303 M parameters, 15 passes; V2-S 21 M, 5 passes);
- family macro-F1 4-9 points below v2's, the gap largest on families under 1,000 training images;
- order and coarser: within 2 points of v2.

## Pi 5 latency kit (2026-12-04)

`dev/130_pi_latency.py export` wrote six graphs to `/data/au761367/lepinet/pi_family/latency/` with the script itself
(`pi_latency.py`). Weights are random: the compute is real, the accuracy is not measured. Each graph takes uint8
[B, 3, 256, 256], resamples to 224 inside the graph and ends in a cosine head over 3,060 families.

| trunk | parameters (with head) | fp32 | int8 (head fp32) |
|---|---|---|---|
| EfficientNetV2-S | 21.8 M | 102 MB | 45 MB |
| EfficientNetV2-B2 | 10.7 M | 60 MB | 35 MB |
| EfficientNetV2-B0 | 7.5 M | 46 MB | 29 MB |

The head (hidden layer and 3,060 x 1,280 prototypes, about 22 MB in fp32) is most of B0's int8 file, the lepinet
export's lesson again. `bench` ran on the workstation as a functional check only (cores shared with the WI1 suite, so
no reference numbers). On the Pi: `pip install onnxruntime numpy`, then `python3 pi_latency.py bench` in the folder:
batch 1 and 8 at 1 and 4 threads, about 5 minutes, writes `bench_<host>.csv`.

## PF1 smoke (pf1-smoke 12492684, 2026-12-04): stopped by the stop rule

mt's preflight on tol256: train 51,345,773 kept (3,472,946 left out), val 2,856,946 kept (193,190), test 2,853,493
kept (192,259). Step profile, rank 0, 2,000 warm-up and 3,000 measured steps, compiled (reduce-overhead, compiled
optimizer step with CUDA graphs), 192 per GPU, 44 workers per rank (mt `plans/pf1/README.md`):

| measure | value |
|---|---|
| img/s per B200 (DDP lockstep) | 1,348 |
| img/s on 4 B200 | 5,392 |
| step | 142.4 ms |
| device ms per step: forward / backward / optimizer / augment | 79.3 / 46.8 / 9.4 / 2.0 |
| data wait per step | 0.5 ms |
| GPU SM busy | 61-73 % |
| host memory peak | 455 GB |

Full run at this rate: 256.7 M / 5,392 = 13.2 h of steps + 0.85 h = 14.1 h wall, **about 56 B200-h**, above the 32
B200-h line, so mt stopped (1.2 B200-h used).

**My estimate was wrong by a factor of 3.1** (1,348 against 4,200 per B200). I took the one-B200 measurement at batch 256
(2,830 img/s at 256 px), scaled it by FLOPs to 224 px (x 1.31) and allowed for a compile gain. mt's speed notes already
said the V2-S step is host-bound: at batch 64 the GPU was busy 48 % of the time, about 2,600 kernels per step, and
identical runs gave 771-1,861 img/s depending on the host's load. FLOPs do not set EfficientNet's speed here, and a
4-GPU node with 176 loader processes is a loaded host. The 15-pass figure (62 B200-h) was wrong by the same factor.

What the profile suggests: the loader is not the limit (0.5 ms wait), the GPU is idle a third of the time, and the
forward takes longer than the backward (79 against 47 ms), the opposite of the usual 1 : 2. On a GPU-bound step the
forward would be a third of the compute. So the forward is stalled by something other than arithmetic, most likely the
host (launches, synchronisations, or the 176 loader processes competing with the 4 training processes for 192 CPUs).
A diagnosis would time, one factor each: 24 and 32 workers per rank against 44, batch 384 against 192 (speed only), and
a torch.profiler trace of the forward. If the forward drops to about half the backward, the step is about 95 ms
(about 2,000 img/s per B200, 37 B200-h).

## Speed diagnosis (owner, 2026-12-04: "diagnose the speed problem")

One 4-B200 job with pf1-smoke's config, arms one after another, one factor each against A0, 300 warm-up and 600
measured steps each: A0 the smoke repeated (noise reference) with a torch.profiler trace of about 10 steps; A1 24
loader workers per rank instead of 44; A2 batch 384 per GPU (speed only); A3 one GPU without DDP. About 25 min, 1.7
B200-h; no full run from it.

Prediction, written before the job:
- A0 within 15 % of 1,348 img/s per B200.
- A3 (one GPU) at 2,200 img/s or more: the loss is in the 4-rank setting (host load or DDP), not in the model or the
  recipe. If A3 is near 1,350, the recipe is the cause (the 5-rank head, augmentation, or a synchronisation).
- A1 faster than A0 by 20 % or more with the data wait still under 5 ms, if host load is the cause.
- A2 x1.2-1.4 per image, as batch 64 to 256 gave x1.75 on one GPU when the step was launch-bound.
- The trace shows GPU idle gaps inside the forward totalling over 25 ms per step, with the host in launches or a
  synchronisation, not in arithmetic.- Added at mt's proposal before submission: A4 = A0 eager (no compile flags). mt's clue from the smoke: the forward's
  host time (79.34 ms) equals its device time (79.25 ms), whereas a replayed CUDA graph returns to the host at once, so
  the host waits on the GPU inside the forward (a synchronisation, a graph re-record or a fallback). Prediction: A4's
  forward no slower than A0's; if eager is as fast or faster, compile is not helping V2-S under DDP here.

### Result (pf1diag 12492840, mt, 2026-12-04; about 1.8 B200-h, queued 8.7 h before it ran)

img/s per rank / summed over 4; step ms; device ms forward / backward / optimiser / augmentation; data wait ms;
SM busy % per GPU:

| arm | img/s | step | fwd / bwd / opt / aug | wait | SM busy |
|---|---|---|---|---|---|
| A0 smoke repeated, with trace | 1,573 / 6,292 | 122.1 | 67.2 / 39.7 / 8.8 / 2.0 | 0.45 | 40 / 75 / 79 / 78 |
| A1 24 workers | 1,583 / 6,332 | 121.3 | 66.8 / 40.6 / 7.8 / 1.9 | 0.44 | 67 / 65 / 70 / 67 |
| A2 batch 384 | 2,328 / 9,314 | 164.9 | 91.5 / 56.0 / 8.5 / 3.7 | 0.47 | 75 / 75 / 78 / 78 |
| A3 one GPU, no DDP | 4,186 | 45.9 | 12.9 / 26.5 / 2.2 / 1.9 | 0.22 | 79 |
| A4 eager | 1,639 / 6,556 | 117.2 | 59.0 / 43.4 / 7.2 / 1.9 | 0.40 | 69 / 71 / 71 / 73 |

**Cause.** `trainer.py` converts every BatchNorm to SyncBatchNorm under DDP on CUDA. V2-S has 110 BatchNorm layers,
so each step does 110 NCCL all-gathers in the forward and 110 all-reduces in the backward, and each SyncBatchNorm
layer stops the host: 330 `cudaStreamSynchronize` per forward (3 per layer, from `nonzero`/`index` on the gathered
counts), 16.0 ms of host time. The trace's forward (86.5 ms span under the profiler) has the GPU idle for 42.7 ms. The
CUDA graph is cut into 40 pieces with 2,695 eager launches between them, and the top forward op is the NCCL
all-gather, at 13.0 ms. In every DDP arm the host time equals the device time in each section; in A3 the host runs
ahead (forward 2.6 ms on the host, 12.9 on the device). The ViT-L runs were not slow because a ViT has no BatchNorm.

**Predictions scored.**
- A0 within 15 % of 1,348: **no, narrowly**. It ran at 1,573, 17 % faster (1,573 / 1,348 = 1.167).
- A3 at 2,200 or more, so the loss is in the 4-rank setting: **yes**. 4,186 on one GPU; DDP as configured costs
  1 - 1,573 / 4,186 = 62 % of each GPU's throughput.
- A1 at least 20 % faster, if host load were the cause: it was not the cause (+0.6 %, wait still 0.4 ms).
- A2 x1.2-1.4 per image: **no, more**: 2,328 / 1,573 = x1.48. A larger batch amortises the per-layer
  synchronisations.
- Trace idle gaps over 25 ms per forward, with the host in launches or a synchronisation: **yes**: 42.7 ms idle,
  16.0 ms of it in synchronisation.
- A4's forward no slower than A0's: **yes**, 59.0 against 67.2 ms. Compile does not help V2-S while SyncBatchNorm
  cuts its graph.

My estimate of 4,200 per B200 (FLOP scaling of a one-GPU measurement) was right for one GPU. I did not check what
DDP adds to a BatchNorm network; mini_trainer had only trained ViTs under DDP. GPU0's 40 % in A0 is probably the
profiler on rank 0 (inference: A1-A4, without the trace, show no dip).

**Proposed (mt), owner's decision.** An opt-in `sync_batchnorm` setting in mini_trainer, default True so nothing
else changes; PF1 sets it False: plain per-GPU BatchNorm over 192 images, enough for its statistics (SyncBatchNorm
is for small per-GPU batches). One confirmation arm before the full run: 4 B200, compiled, 300 + 600 steps, about
0.4 B200-h. The full run at A3's rate, if DDP's gradient all-reduce costs little (a projection, not measured): 4 x
4,000 = 16,000 img/s summed, 5 x 51,345,773 = 256.7 M samples, 4.5 h, about 18 B200-h instead of 56.
`find_unused_parameters=True` also costs host time; left unchanged (one factor).

### Confirmation and full run (pf1-run 12494038, mt 15487c2, 2026-12-05)

Owner GO 2026-12-05: per-GPU BatchNorm for PF1, a confirmation profile, and the full run at once in the same job if
the summed rate reaches 11,000 img/s. mt added `sync_batchnorm` (config key and `--no-sync-batchnorm`, default True).

| measure | pf1-smoke (SyncBatchNorm) | confirmation (`sync_batchnorm` false) |
|---|---|---|
| img/s per rank | 1,348 | 2,807 |
| img/s summed, 4 B200 | 5,392 | **11,227: gate passed** |
| step ms | 142.4 | 68.4 |
| device ms forward / backward / optimizer | 79.3 / 46.8 / 9.4 | 14.7 / 36.5 / 11.6 |
| SM busy % per GPU | 65.5 / 64.7 / 61.0 / 72.5 | 64.8 / 60.4 / 63.0 / 61.1 |

The forward is fixed (host 5.6 ms against device 14.7: the CUDA graph replays again). The backward still takes 36.5 ms
against 26.5 on one GPU without DDP (pf1diag A3): DDP's gradient all-reduce and `find_unused_parameters=True`, left
unchanged (one factor). **My projection is scored: wrong.** I assumed A3's rate minus a little, 4 x 4,000 = 16,000
img/s and 18 B200-h; the run gets 2,807 per rank, 67 % of A3's 4,186. Steps: 256.7 M / 11,227 = 22,865 s = 6.35 h;
with five validations, test prediction and export about 7.7 h wall, 4 x 7.7 = **about 31 B200-h**. Training started
22:28, expected end about 06:00 on 2026-12-06; cap 9 h, auto-extend to 13 h. Trap crops follow as e-pf1 (1 B200, after
the run). Next time a BatchNorm network trains under DDP here, `find_unused_parameters=False` is the next factor to
test (an inference, not measured).

**A folder-name slip, fixed in the run (2026-12-06).** The 12-04 smoke's folder `tmp-runs/pf1_v2s_family_s42` (logs,
no weights) still existed, so mini_trainer wrote the run to `pf1_v2s_family_s42_1`, while the job's test prediction,
export and e-pf1 read `pf1_v2s_family_s42/weights/`. They would have failed at about 05:00. mt's permission check
blocked the fix job, and the owner submitted it on a 1/7 B200 MIG slice (CPU hours are short): pf1-link 12494144
renamed the old folder to `pf1_v2s_family_s42_attempt20261204` (10 of 10 entries kept) and linked
`pf1_v2s_family_s42 -> pf1_v2s_family_s42_1` (relative); the job log shows the weights and summary.csv through the
link (PF1 LINK OK). The link resolves inside jobs; `ucloud files ls` does not follow it, so read `_1` from outside.
Before a submit, check that the run folder does not already exist.

**Test fold: PF1 against v2 (pf1-run 12494038, done 2026-12-06 06:08; mt's comparison).** Training took 6.54 h at
11,300 img/s. Every one of the 3,045,752 test images was predicted; the 2,853,493 whose true family is one of PF1's
3,060 are scored, the 192,259 of removed families are the open set. Same rows and scorer for all three models; v2's
family is the marginal of its species head; "restricted" = v2 answering only among PF1's 3,060 families (the first of
v2's stored top 3 that PF1 has; 281 rows have none and count wrong). Labelled macro-F1 = mean F1 over the 2,860
families with a true test row; mm = mini_metrics' convention, a predicted-only family counts as 0.

| test fold, kept rows | PF1 (V2-S, 21 M, 5 passes) | v2 (ViT-L, 303 M, 15 passes) | v2 restricted |
|---|---|---|---|
| family acc1 | 84.42 | 96.45 | 96.46 |
| order / class / phylum / kingdom acc1 | 90.01 / 97.47 / 98.73 / 98.99 | 97.59 / 99.01 / 99.38 / 99.50 | family only |
| family macro-F1, labelled | 0.708 | 0.880 | 0.881 |
| family macro-F1, mm (predicted-only families) | 0.685 (94) | 0.781 (362) | 0.868 (42) |
| labelled, families under 1,000 training images (1,246) | 0.620 | 0.815 | 0.817 |
| labelled, families with 1,000 or more (1,614) | 0.775 | 0.930 | 0.930 |

Finer bins, labelled, PF1 against v2 restricted: 0-100 images 0.577 / 0.755; 100-1 k 0.636 / 0.840; 1 k-10 k 0.747 /
0.917; 10 k+ 0.824 / 0.953. Open set: AUROC 0.856 (positive = kept-family images, score = PF1's top-1 family
probability; 58 % of images share a score, and averaging ties gives 0.856054, the same). The run's own validation
agrees with the test (family acc1 84.40 against 84.42); by epoch 70.9, 76.0, 80.0, 83.2, 84.4, and training accuracy
(83.8 at epoch 5, under sqrt oversampling and augmentation) stays below validation: the model is underfit, not
overfit. Release export verified (trunk.onnx top-1 agreement 1.0000, fp16 0.9967, 300 images).

**Predictions scored.**
- Family acc1 2-5 points below v2: **wrong**, 12.0 below (84.42 against 96.46 restricted).
- Family macro-F1 4-9 points below, the gap largest under 1,000 training images: **wrong on size** (17.3 points,
  labelled, against restricted), **right on direction** (-0.197 under 1,000, -0.155 over).
- Order and coarser within 2 points: **wrong at order** (-7.6), right at class (-1.5), phylum (-0.6) and kingdom (-0.5).

I sized the gap from model size and passes, and expected family, a coarse rank, to forgive a small model. It does
not: v2's family answer is the sum of a 190,199-species head trained 15 passes at ViT-L capacity, and at family it is
nearly as good as at order. **The measurement check: PF1 did start from ImageNet.** The job's preflight downloaded
torchvision's `efficientnet_v2_s-dd5fe13b.pth` (IMAGENET1K_V1), and the trained first convolution still correlates
0.841 with it (-0.029 with a random init; deeper blocks 0.82 / 0.86 / 0.70 / 0.49 against about 0). The config's
`pretrained_backbone: false` is only the learning-rate schedule's key. So the gap is the model and its training. Whether the gap matters for
the Pi is the trap crops' question: 23 moth families, below.

**Trap crops: the reference and a prediction, written 2026-12-05 while PF1 trains.** e-pf1 scores PF1 on the
47,905 Danish light-trap crops (TL16's crops and views) at family rank and above. True family: the ToL family of the
crop's species (`map_species.csv` tol_class), or GBIF's familyKey for 585 crops without one; all 47,905 fall inside
PF1's 3,060 families, so none is left out. mt's reference, ToL v2's family marginal from the TL16 cached features
through the release head (it matches e-tol-bundle's species argmax on 99.992 % of crops). acc1 = share of crops whose
top family is right; macro-F1 "mm" = mini_metrics' convention, a family predicted but never labelled counts as F1 0;
"labelled" = mean over the labelled families only.

| v2, family rank | acc1 | macro-F1 mm | macro-F1 labelled |
|---|---|---|---|
| trap, one view | 0.938 | 0.130 | 0.783 |
| trap, tta3bm (three views) | 0.960 | 0.223 | 0.815 |
| probe, tta3bm | 0.952 | 0.279 | 0.771 |
| probe-HO, tta3bm | 0.966 | 0.422 | 0.878 |

Only 23 families are labelled on the trap set, and v2 predicts 61-116 others, so mm is mostly those zeros; acc1 and
labelled macro-F1 are the readable measures, and 23 families make the macro average noisy. Predictions for PF1,
tta3bm, trap set:
1. acc1 0.91-0.95: below v2's 0.960, by more than in distribution (2-5 points), because a 21 M-parameter CNN trained
   5 passes transfers less well to a new domain than a ViT-L trained 15.
2. labelled macro-F1 0.70-0.80 (v2 0.815).
3. mm macro-F1 above v2's 0.223: PF1 cannot name the 1,979 families it dropped, so it has fewer predicted-only
   families to count as zeros. This is the vocabulary, not the model, so mt adds v2 restricted to PF1's 3,060 families
   as a second reference, and that is the fair comparison (`AGENTS.md` section 4). I expect the restriction to move
   v2's acc1 by under 1 point.
   How mt restricts (2026-12-05): trap crops, the dropped families' logits set to -inf before the softmax; test fold
   (dev/126 keeps v2's top 3 per rank), the first of v2's top 3 that PF1 has, which equals the restricted argmax;
   281 of 2,853,493 kept rows have none of the three and are scored wrong (at most 0.01 points of acc1). Order and
   coarser stay unrestricted v2 (restricting them needs the full outputs).
   **The restriction, scored before PF1 lands: right, and it undercuts prediction 3's reason.** Restricted v2 has the
   same acc1 and labelled macro-F1 as the full v2 in all four rows; mm moves only on one view (0.130 to 0.135), where
   v2 put 0.02-0.04 % of crops on dropped families, all wrong either way; with three views none. So v2's
   predicted-only families are nearly all inside PF1's 3,060, and if PF1's mm beats v2's, the dropped vocabulary is
   not why.

**Trap crops: PF1 against v2 (e-pf1 12494171, mt, 2026-12-06).** Same crops, views and scorer as the reference above;
acc1 / macro-F1 mm / macro-F1 labelled. Restricted v2 equals v2 on every row except mm on one view.

| set (crops, labelled families) | views | PF1 | v2 |
|---|---|---|---|
| trap (47,905, 23) | one | 0.708 / 0.029 / 0.435 | 0.938 / 0.130 / 0.783 |
| trap | tta3bm | **0.808** / 0.053 / 0.519 | **0.960** / 0.223 / 0.815 |
| probe (15,200, 21) | one | 0.696 / 0.046 / 0.478 | 0.929 / 0.174 / 0.738 |
| probe | tta3bm | 0.798 / 0.089 / 0.570 | 0.952 / 0.279 / 0.771 |
| probe-HO (2,455, 12) | one | 0.774 / 0.080 / 0.461 | 0.950 / 0.335 / 0.754 |
| probe-HO | tta3bm | 0.853 / 0.151 / 0.579 | 0.966 / 0.422 / 0.878 |

Per family, trap, tta3bm, PF1 against v2: Erebidae 0.82 / 0.96, Geometridae 0.87 / 0.98, Noctuidae 0.76 / 0.97,
Crambidae 0.80 / 0.98. PF1's largest errors stay among moth families (Noctuidae to Tortricidae 662 and to Erebidae
608; Geometridae to Erebidae 428 and to Crambidae 426). On the trap set with three views, PF1 predicts 204 families
never labelled there, v2 61.

**Trap predictions scored: all wrong.** (1) acc1 0.91-0.95: 0.808. (2) labelled macro-F1 0.70-0.80: 0.519. (3) mm
above v2's 0.223: 0.053, because PF1 scatters onto 204 unlabelled families against v2's 61. I first read the gap
(15 points on traps, 12 on the test fold) as mostly the model. **That was a mistake: I compared trap moths with all
taxa.** mt's split of the test fold by order, family acc1 / labelled macro-F1, PF1 against v2 restricted:

| test-fold rows | PF1 | v2 restricted |
|---|---|---|
| Lepidoptera (395,930; 115 families) | 0.925 / 0.834 | 0.989 / 0.966 |
| not Lepidoptera (2,457,563; 2,745) | 0.831 / 0.705 | 0.961 / 0.878 |

On moth photos PF1 trails by 6.4 points; on trap moths by 23.1 with one view and 15.2 with three. **Most of the trap
gap is the trap domain**, which hurts PF1 far more than v2.

**Framing.** The first view reaches PF1 exactly as it trained (mt rebuilt the reader on CPU: argmax agreement 1.000
on 64 crops; note the reader resamples the 256 px square to 224, it does not centre-crop). Per view alone, trap
acc1: r0 0.708, rot-30 with 25 % border padding 0.775, rot+30 padded 0.777, all three 0.808. Each padded view beats
the plain one by 7 points: PF1 does better when the moth is smaller in the frame. Training photos show organisms with
context; trap crops are tight boxes, and PF1's augmentation never zooms out (zoom 1.0-1.1).

**Padding alone (e-pfpad 12494173, one MIG slice, 2026-12-06).** One factor: a 25 % border, no rotation, filled either
by repeating the edge pixels (pad25) or with the border's mean (pad25bm). PF1's plain view matched e-pf1 on 99.998 %
of crops. Single views, family acc1 / labelled macro-F1:

| view | model | trap (47,905) | probe (15,200) | probe-HO (2,455) |
|---|---|---|---|---|
| plain | PF1 | 0.708 / 0.435 | 0.696 / 0.477 | 0.773 / 0.461 |
| plain | v2 | 0.938 / 0.783 | 0.928 / 0.738 | 0.950 / 0.754 |
| pad25 (edge) | PF1 | 0.806 / 0.526 | 0.795 / 0.587 | 0.838 / 0.574 |
| pad25 (edge) | v2 | 0.951 / 0.818 | 0.946 / 0.829 | 0.952 / 0.792 |
| pad25bm | PF1 | 0.799 / 0.511 | 0.786 / 0.567 | 0.847 / 0.587 |
| pad25bm | v2 | 0.958 / 0.829 | 0.952 / 0.824 | 0.970 / 0.836 |
| three views (tta3bm) | PF1 | 0.808 / 0.519 | 0.798 / 0.570 | 0.853 / 0.579 |
| three views (tta3bm) | v2 | 0.960 / 0.815 | 0.952 / 0.771 | 0.966 / 0.878 |

One padded view gives PF1 all of the three views' gain (trap 0.806 against 0.808) at a third of the compute; rotation
adds nothing; the fill hardly matters. v2 gains 1-2 points from padding. So about 10 of PF1's 23 trap points behind v2
were framing. With padding, PF1 still trails v2 by about 15 points on traps against 6.4 on moth test photos: after
framing, the trap domain still costs PF1 about 9 points more than it costs v2.

**Would v2 itself fit the Pi's budget? (workstation timing, 2026-12-06).** ONNX Runtime 1.27 on the workstation's
CPU, batch 1, uint8 256 px, random input, cores 0-3 pinned (a proxy, not a Pi): V2-S fp32 44 ms per crop on one
thread, 34 on four; v2's `trunk.onnx` (ViT-L/16) 960 ms on one thread, 942 on four (four threads did not help here).
The budget is 4.8 s per crop. If a Pi 5 core is 3-10 times slower than this one, v2's trunk takes 3-10 s per crop
(an inference; only a Pi can say), so it may fit on a quiet night and would not on a peak one without a faster
setting (int8, fewer crops, or the detector's confidence to skip crops).

## PF2: PF1 fine-tuned on AMI trap crops labelled by v2 (owner GO 2026-12-06)

The owner chose option B: "Careful to only use the AMI crops that are confident enough, not to integrate dirt or
noise, and to balance a bit the dataset. We have probably a long tail distribution and many of these images are
timelapse images with a lot of duplicates. And there may be some of the crop that are the actual flemming hand
annotated images." One factor against PF1: the training data gains trap crops with v2's family as the label. The
padded view stays at evaluation.

Data rules (mt plans, no GPU before the counts and a cost estimate go to the owner):
- **Confident labels only:** v2's back-off answer at family or finer (abovethreshold true, the 95 % precision
  thresholds), the family among PF1's 3,060, and the joined order head agreeing on the order (two models agreeing).
  No Other, egg batches, vegetation or dirt.
- **Duplicates:** timelapse frames of one insect collapse to one or a few crops: within a trap and night, crops whose
  v2 embeddings have cosine at or above a threshold mt calibrates by eye on samples.
- **Balance:** a cap per family and per trap-night, so a few abundant families and busy nights do not dominate.
- **No leakage:** every trap-night that holds a Flemming crop (trap, probe, probe-HO) is left out whole, not only the
  crops themselves, since timelapse duplicates of an annotated moth would leak.

**Amended by the owner (2026-12-06): keep Other.** "You should keep the Other category. It needs to be trained on some
of those. Don't we have vegetation in our 3000 families?" Plants are in: PF1 keeps 704 plant families (24.9 M of its
51.3 M training images) and 518 fungal ones. What ToL lacks is a class for crops that are no organism (dirt, debris,
blur) and trap vegetation (leaf fragments on the sheet, which v2 reads as moths: Vegetation F1 0.418 by v2's names,
RESULTS BT12). So PF2 adds:
- **Other**, one new class with itself as its parent at every rank (family to kingdom), so every rank still sums:
  AMI crops the joined head calls Other where v2 has no confident rank (two models agreeing), egg batches included
  as in Kim's scheme;
- **trap vegetation**: crops the joined head calls Vegetation, labelled Plantae with the finer ranks unknown if
  mini_trainer can leave a rank out of the loss, otherwise a family "trap vegetation" under Plantae.
PF2 is therefore a deliberate bundle against PF1 (trap crops, Other, trap vegetation), at the owner's request.

**mt's first plan (2026-12-06 08:29, before the Other amendment; plans/pf2/ in mt's campaign).** Filters, crops left:
10,994,003 labelled; v2 confident at family or finer 5,073,495; family in PF1's 3,060: 5,019,959; not Other or
Vegetation 4,945,236; the joined head agrees 4,579,646; long side at least 64 px 3,977,278; duplicates collapsed
(cosine 0.85 within a trap-night; by eye 10 of 12 pairs at 0.85-0.90 are the same insect, 3 of 12 at 0.80-0.85)
1,899,651; 200 per trap-night 986,780; 5,000 per family 267,309 (363 families; 10,000 per family gives 386,772). Mix
1:1 with ToL photos drawn as PF1 drew them; 5 epochs of 535 k from PF1's last.pt, lr 1e-4; about 1 B200-h on a MIG
slice. **Leakage.** Flemming's crops come from avjf_denmark's 12 traps (LV, OH, SS 1-4), 2022-06-15 to 2023-11-07;
ERDA's avjf starts 2023-11-09, so (trap, night) matches nothing. But those 12 traps give 34 % of the selection
(2024-2025): same sites and backgrounds as both expert sets. Kim's MCC24 crops are from the same 12 traps too:
78,319 dated 2022-06-16 to 2023-11-09 (25 on ERDA's first date), and 46,804 with only a day of year (year unknown).
**Checked (mt, 2026-12-06 08:41):** no Kim crop is in ERDA. By the noon rule Kim's last night is 2023-11-08 (the 25
crops stamped 11-09 are before noon), so a (trap, night) +-1 day match removes nothing; a (trap, day of year, any
year) match would remove 2.17 M ERDA crops and proves nothing; v2 embeddings of all 125,135 Kim crops against every
ERDA crop of the same trap reach at most 0.97 cosine, none 0.98 (73 reach 0.95, 62 of them dated 2022-2023, so 0.95
is look-alikes). Limit: no positive control for one crop cut by two pipelines. Amended counts, all / without
avjf_denmark, after 64 px, dedup, night cap and caps of 5,000: families 267,309 / 215,235 (363 / 345 families, all 23
of Flemming's scored families in both), Other 5,000 / 5,000 (of 32,588 / 16,957 after the night cap), trap vegetation
5,000 / 5,000 (of 111,183 / 67,279); egg batches exist only in avjf (199 after dedup). mt cannot train a rank left
unlabelled, so trap vegetation is its own family under Plantae: 3,062 families, a 3,062 x 17 matrix to Kim's 16 and
Other. About 1 B200-h either arm. **Owner's decisions (2026-12-06):** avjf_denmark left out entirely, except its 199 egg batches in
Other; no size cutoff, confidence filters only; caps 10,000 per family, 15,000 for Other and for trap vegetation;
dedup at cosine 0.85, 200 per trap-night, 1:1 ToL replay, 5 epochs from PF1's last.pt. **pf2-data 12494224 (2026-12-06, 53 min on one MIG slice):** 369,891 crops
cut from 203,595 ERDA images, none failed (families 339,891, Other 15,000 with avjf's 200 egg batches, trap vegetation
15,000; crops as squares of 1.25 x the box's long side, border-mean fill outside the frame); ToL replay 350,932
training rows over all 3,060 families and 50,154 validation rows; shards train 701,299, val 69,678 (validation = the
crops of 5 % of trap-nights), every label read with the 3,062-family spec, `verify --full` OK.

**pf2-train 12494260 (2026-12-06, 1 h 22 min on one MIG slice, 776 img/s, last.pt sha256 9386524b...).** From
`logs/summary.csv`. Validation is the mixed set (69,678 rows: 19,524 AMI crops of held-out trap-nights and 50,154 ToL
photos), so it is not comparable with PF1's ToL-only 84.40. Macro-F1 is over the families in the validation set.

| epoch | train loss | val loss | family acc1 | family macro-F1 | order acc1 |
|---|---|---|---|---|---|
| 1 | 1.657 | 1.268 | 80.96 | 0.718 | 89.52 |
| 2 | 1.159 | 1.213 | 81.83 | 0.722 | 89.87 |
| 3 | 1.016 | 1.185 | 82.33 | 0.727 | 90.20 |
| 4 | 0.910 | 1.174 | 82.52 | 0.727 | 90.29 |
| 5 | 0.859 | 1.167 | 82.60 | 0.730 | 90.30 |

mt first reported 81.8 for epoch 1: the progress bar's median of the last 20 batches, not the epoch mean. Scores
from now on come from summary.csv only. The prediction is scored by e-pf2 12494310 (test fold, Flemming's trap
sets, Kim's crops).

**e-pf2 12494310, trap and Kim results (2026-12-06; scored locally by mt, `score_pf2_kim.py` in plans/pf2).**
Flemming's crops, family rank, crops whose true family is among PF1's 3,060; an answer of Other or trap vegetation
counts as wrong (PF2 gives one on 215-332 of 47,905 crops). Accuracy / labelled macro-F1:

| view | model | trap | probe | probe-HO |
|---|---|---|---|---|
| pad25 | PF1 | 0.806 / 0.526 | 0.796 / 0.587 | 0.838 / 0.574 |
| pad25 | PF2 | 0.922 / 0.745 | 0.914 / 0.720 | 0.920 / 0.751 |
| pad25bm | PF2 | 0.927 / 0.732 | 0.918 / 0.718 | 0.934 / 0.787 |
| pad25bm | v2 | 0.958 / 0.829 | 0.952 / 0.824 | 0.970 / 0.836 |
| tta3bm | PF2 | 0.917 / 0.720 | 0.911 / 0.709 | 0.924 / 0.803 |
| tta3bm | v2 | 0.960 / 0.815 | 0.952 / 0.771 | 0.966 / 0.878 |

One view without a border: PF1 0.708, PF2 0.858, v2 0.938. For PF2 one padded view beats three views, unlike PF1
and v2: the rotated views send more crops to Other.

Kim's MCC24 (125,123 crops with a trap code), through the fixed 3,062 x 17 map (`kim17.json`), argmax over 17 with
Other counted wrong, macro-F1 over Kim's 16 per site (accuracy), and the mean of the three sites as in RESULTS BT12:

| model | LV | OH | SS | mean of 3 |
|---|---|---|---|---|
| joined head, site held out (BT12) | 0.896 (0.951) | 0.886 (0.965) | 0.898 (0.948) | **0.893** |
| ERDA product (joined head x v2's mass on the 16) | 0.900 (0.951) | 0.853 (0.938) | 0.913 (0.944) | 0.889 |
| v2 + dev/115 matrix, argmax over 16 (BT12) | 0.853 (0.926) | 0.753 (0.881) | 0.838 (0.848) | 0.815 |
| PF2 padsqbm + kim17 | 0.879 (0.941) | 0.791 (0.900) | 0.869 (0.879) | **0.846** |
| PF2 tta3bm + kim17 | 0.869 (0.934) | 0.769 (0.890) | 0.842 (0.814) | 0.827 |
| PF1 padsqbm + kim17 | 0.734 (0.833) | 0.692 (0.805) | 0.727 (0.742) | 0.718 |

PF2 answers Other on 532 of Kim's crops (padsqbm). **Held out?** PF2's training holds no crop from Kim's 12 traps:
avjf_denmark was left out (its family and vegetation pools hold 0 avjf crops), except 200 egg batches labelled
Other, a class outside Kim's 16. Its labels passed through the joined head, which was fitted on Kim's crops of all
three sites, so Kim's labels reach PF2 indirectly, through other traps' images.

**Scored.** Trap family acc1 with one padded view (pad25): predicted 0.87-0.92, got 0.922, at the top of the range.
Labelled macro-F1 on traps: predicted 0.60-0.70, got 0.745, above it. Both underestimated what fine-tuning on the
trap domain recovers; PF2 trails v2 by 3-4 points of accuracy on traps, against 15 for PF1. The test-fold prediction
(drop of at most 1 point) is scored below.

**Test fold (e-pf2 done 18:40, fail=0; the test-fold prediction took 5.2 h at 160 img/s on a MIG slice, the job
extended from 6 to 8 h).** The tol256 test fold, 2,853,493 rows whose true family is among PF1's 3,060 (192,259 of
3,045,752 left out), the same rows as PF1's comparison; an answer of Other (123 rows) or trap vegetation (1,778)
counts as wrong.

| acc1 | PF2 | PF1 | v2 |
|---|---|---|---|
| family | 0.826 | 0.844 | 0.965 |
| order | 0.889 | 0.900 | 0.976 |
| class | 0.972 | 0.975 | 0.990 |

Family macro-F1 over the 2,860 labelled families: PF2 0.680, PF1 0.708, v2 0.880. By the family's training images,
PF2 / PF1: under 100 0.542 / 0.577, 100-1,000 0.602 / 0.636, 1,000-10,000 0.723 / 0.747, over 10,000 0.804 / 0.824.

**Scored.** Predicted a test-fold drop of at most 1 point with ToL photos in the mix; got 1.8 (acc1) and 2.8
(macro-F1): a miss. The loss is spread evenly over the size bins, so it is not the tail alone, and the two new classes
take 0.07 % of rows: PF2 forgets some of the photo domain under a 1:1 replay of 350 k ToL rows (about 115 per family)
at lr 1e-4 for 5 epochs (an inference; replay ratio and learning rate were not varied). Net: +11.6 points on trap crops
and +12.8 macro-F1 on Kim's 16 (mean of 3 sites), against -1.8 on ToL photos.

**Release plan (owner, 2026-12-06).** After PF2: public on the owner's Hugging Face account, with a matrix on top of
the family probabilities that sums them into Kim's 16 categories and Other (each family to one column, Other's class
and every family outside the 16 to Other), scored on Kim's crops against the joined head before release.

**Release GO (owner, 2026-12-06 evening).** "We can keep PF2 as the released model so far on Hugging Face. You can
start preparing it. For the license, I would go for non-commercial like V2. I would ignore Dino V3 license for now,
and probably for later as well." Public, on the owner's account (proposed `gmougeot/lepinet-family-effnetv2s`),
CC-BY-NC-4.0 as for the September releases. The card also says that the trunk started from torchvision's ImageNet-1k
weights, whose images are licensed for non-commercial research and education only, as the owner asked ("If it has
to be mentioned somewhere, do it"). As for ToL v2: mt builds the folder with `mt_release package-hf`
(ONNX fp32, family head with order to kingdom marginalised, `predict.py` with Kim's 16 + Other through `kim17.json`,
pad25bm by default), checks it against e-pf2's logits, and the owner uploads; card text in `dev/132_pf2_hf_release/`.

**PK1: a learned head for Kim's 16 on PF2's frozen trunk (owner GO 2026-12-06: "Yes do it").** The owner asked
whether a small head trained on Kim's labels would beat the fixed family-to-category map, as the joined head beat v2's
map (0.893 against 0.815, BT12). Method, written before the fit: PF2's family logits on Kim's crops (e-pf2's padsqbm,
fp16s plus the stored maxima, 3,062 per crop) are the input; a multinomial logistic regression over the 16 with
dev/115's recipe (inputs standardised on the training part, L2 penalty, C from dev/123's grid chosen by macro-F1 on a
random 10 % of the training part, torch L-BFGS); each site predicted by the fit on the other two, as BT12. The logits
are a fixed function of the frozen 1280-d embedding (cosine head), so this is a head on the frozen trunk; no GPU.
Scored per site, macro-F1 over the 16 and accuracy, mean of 3 sites, against the map on the same rows: argmax of the
summed family probabilities over 17 (what `predict.py` ships) and the top family's category (mt's scoring, 0.846).
Shipped form: Other's probability from the map (the Other class and every family outside the 16), the 16 from the
head times 1 - P(Other); scored with and without that gate. **Prediction:** mean macro-F1 0.846 -> 0.87-0.89, below
the joined head's 0.893 (its embedding joins v2's and the ViT-L's); the largest gains on Vegetation, Diptera
Tipulidae and Ephemeroptera, where the map lost most for v2; the gate costs under 0.5 point.

**PK1 result (2026-12-06, `/data/au761367/lepinet/pi_family/kim_head/`; 5-28 min per framing on 4 cores).** Macro-F1
over the 16 per held-out site (accuracy), on the 125,123 crops with a site; "gated" is what ships (Other from the map,
P(16) x (1 - P(Other))):

| framing | method | LV | OH | SS | mean of 3 |
|---|---|---|---|---|---|
| square (padsqbm) | map, top family (mt's 0.846) | 0.879 (0.941) | 0.791 (0.900) | 0.869 (0.879) | 0.846 |
| square | map, summed probabilities | 0.881 (0.943) | 0.798 (0.902) | 0.869 (0.871) | 0.849 |
| square | learned head | 0.905 (0.956) | 0.876 (0.961) | 0.890 (0.946) | 0.890 |
| square | learned head, gated | 0.904 (0.955) | 0.874 (0.960) | 0.889 (0.942) | **0.889** |
| margin (pad25bm) | map, summed probabilities | 0.875 (0.938) | 0.783 (0.896) | 0.859 (0.859) | 0.839 |
| margin | learned head, gated | 0.884 (0.948) | 0.867 (0.958) | 0.885 (0.938) | **0.878** |

C (dev/123's grid, chosen on 10 % of the training part): 0.01 in 5 of 6 folds, 0.03 in one; the lower edge again, as
on E18, and the inner scores differ by under 0.003 between 0.01 and 0.03. Per category, pooled, square, map (summed)
-> gated head: Diptera Tipulidae 0.763 -> 0.927, Ephemeroptera 0.820 -> 0.965, Vegetation 0.809 -> 0.869, Neuroptera
0.936 -> 0.994, Trichoptera 0.937 -> 0.983; losses on Diptera Trichocera 0.377 -> 0.306, Araneae 0.966 -> 0.942,
Hemiptera 0.963 -> 0.942. PF2's map already does far better on Vegetation than v2's (0.809 against 0.418): the trap
vegetation class at work.

**Scored.** Predicted 0.87-0.89 below the joined head's 0.893: got 0.889 (square), a hit; the largest gains on
Vegetation, Tipulidae and Ephemeroptera: Tipulidae and Ephemeroptera are the two largest, Vegetation fourth, a hit;
the gate costs 0.1 point, under the predicted 0.5. A head of 3,062 x 16 weights on a 26 M-parameter family model
comes within 0.4 point of the joined head on v2's and the ViT-L's embeddings. **Release:** the head fitted on every
crop with a site, on margin-framed logits, the release's default framing (`pad25bm_head.npz`, C = 0.01); its
held-out-site estimate is 0.878, replacing the map's 0.839 for that framing.

**Does PK1's head overfit Denmark? (owner, 2026-12-06: "I'm scared ... that it overfit the danish traps and
performs poorly in other countries.")** The site-held-out test moves between three Danish sites with one trap design
and an overlapping fauna, so it cannot answer this. The one mechanism I could name, a family that never fires in
Denmark getting a tiny standard deviation and a blown-up input, is absent: the per-family standard deviations on
Kim's crops run from 0.91 to 6.8 (median 1.92). Test: AMI-Traps (`/data/au761367/benchmarks/ami/ami_traps`, the
AMI paper's expert-annotated crops; 51,210 crops: Central America 1,252, north-eastern America 26,678, western Europe
23,280, the last partly Danish frames). Every crop is labelled moth or non-moth; 14,105 moths carry a taxon, which
gives a family for most. PF2 through the release's own `predict.py` reader and `model.onnx`, margin framing, the
released head (fitted on all of Kim's crops) against the summed map, per region: (a) moth or not, a moth answer
being Lepidoptera Macros or Micros; (b) macro or micro, on the moths whose family the map places in one of the two.
The labels have no other categories, so the other 14 are not tested abroad. **Prediction:** (a) the head within 2
points of the map's balanced accuracy in every region; (b) the head within 2 points of the map in western Europe and
north-eastern America, and within 5 in Central America, where the fauna is least like Denmark's. A head clearly
behind the map outside Europe would be the overfit the owner fears, and the release would ship the map instead.

**Against Kim's own classifier (owner, 2026-12-06: "show that this new order model is clearly better than Kim's
order classifier ... either on a test set outside his, or using his training pipeline ... we might already have some
numbers, like held out sites").** Already measured, his 125,123 crops with a site, each site predicted by a model
that never saw it, macro-F1 over the 16:

| model | needs Kim's labels | LV | OH | SS | mean of 3 | pooled |
|---|---|---|---|---|---|---|
| his recipe retrained (BT2: ResNet50, 128 px, last epoch) | yes | 0.828 | 0.844 | 0.865 | 0.846 | 0.870 |
| PF2 + the fixed map, margin | no | 0.875 | 0.783 | 0.859 | 0.839 | 0.876 |
| PF2 + PK1's head, margin (the release) | yes | 0.884 | 0.867 | 0.885 | 0.878 | 0.903 |
| PF2 + PK1's head, square | yes | 0.904 | 0.874 | 0.889 | 0.889 | 0.916 |

BT2 moves 5-12 points per site between epochs (LV 0.742-0.850); against the mean of its last five epochs (LV 0.800,
OH 0.843, SS 0.853) the release head leads by 8.4, 2.4 and 3.2. On his own random split his published checkpoint
scores 0.970, a best-of-25 epoch on the list it is reported on; a random split shares sites and nights. Off his
domain, already measured: on 27,898 ToL photos in his 15 arthropod categories his published model scores 0.130
(BT6); on the owner's mothbot export it calls 53 % of box tree moths Lepidoptera, ours 100 % (BT8, v2's joined head);
on the 11 M ERDA crops Lepidoptera recall 0.766 against 0.997 (BT9, owner-checked samples, v2's joined head).

Two new measurements, local CPU: (1) his published model (`dhc_best_128.pth`, his preprocessing as dev/118) on the
AMI-Traps crops above, beside PF2's map and head; (2) PF2's map and head on BT6's 27,898 photos, framing margin (the
release's default), scored as BT6 (as shipped, and restricted to the 15). **Predictions:** (1) outside Europe, moth or
not, PF2's head at least 3 points of balanced accuracy above his model, and at least 3 above it on macro or micro;
western Europe, partly his traps, within 2 either way. (2) PF2's map 0.93-0.96 on the photos (v2 summed 0.974; PF2's
families are weaker); PF2's head far lower, 0.5-0.8, since it was fitted on trap crops, as head (a) fell to 0.357.
If (2) holds, the release's `kim17` is for trap crops only, and the card must say so.

**AMI-Traps, head against map (21:50; `ami_traps_check.py`, 51,210 crops in 25 min at 33/s; Kim's model follows).**

| region (crops; moths with a family) | moth or not, balanced acc: map / head | non-moth recall: map / head | macro or micro: map / head |
|---|---|---|---|
| Central America (1,252; 236) | 0.931 / 0.915 | 0.914 / 0.893 | 0.873 / 0.826 |
| north-eastern America (26,678; 6,994) | 0.825 / **0.945** | 0.691 / 0.922 | **0.942** / 0.879 |
| western Europe (23,280; 3,614) | 0.863 / **0.963** | 0.766 / 0.960 | 0.937 / 0.941 |

Moth recall is 0.94-0.97 for both everywhere. **Scored:** (a) right in western Europe and north-eastern America, where
the head is 10-12 points ahead (the map calls a third of non-moths moths), and in Central America (-1.5, within 2);
(b) right in western Europe (+0.4) and Central America (-4.7, within 5), **wrong in north-eastern America (-6.3)**.
So the head is no worse abroad at telling a moth from the rest, far better in fact; what it learned from Denmark is
the macro / micro line, which Kim draws by family and the map applies exactly. **A variant, chosen after seeing this
table, so AMI-Traps no longer tests it without bias:** the head's Lepidoptera probability split between Macros and
Micros in the map's proportions (`head_gate_lepmap`). It must first not cost on Kim's held-out sites.

**Against Kim's published model, off his domain (22:40; `vs_kim.py`, local CPU, his model at 90 crops/s, PF2 on the
photos at 52/s).** AMI-Traps, per region, his model / PF2 + map / PF2 + head / PF2 + head with the map's macro-micro
split (the variant):

| region | moth or not, balanced accuracy | macro or micro, on moths with a family |
|---|---|---|
| Central America | 0.858 / 0.931 / 0.915 / 0.915 | 0.407 / 0.873 / 0.826 / 0.843 |
| north-eastern America | 0.893 / 0.825 / 0.945 / 0.945 | 0.662 / 0.942 / 0.879 / **0.945** |
| western Europe | 0.948 / 0.863 / 0.963 / 0.964 | 0.925 / 0.937 / 0.941 / 0.942 |

On Kim's held-out sites the variant scores 0.879 (mean of 3), against 0.878 for the gated head: no cost. BT6's 27,898
ToL photos, macro-F1 over the categories present, as shipped: his model 0.130, PF2 + map **0.891** (15-way 0.889),
PF2 + head 0.570, the variant 0.584.

**Scored.** (1) Outside Europe PF2's head leads his model by 5.7 (Central America) and 5.2 (north-eastern America)
points on moth or not, and by 42 and 22 on macro or micro; western Europe +1.5 and +1.6: all right. His model's
macro / micro line collapses where the moth families are not Denmark's (0.41 in Central America). (2) PF2's map on
photos 0.891, predicted 0.93-0.96: wrong, about 4 points lower than predicted (PF2 trails v2 on photos, test fold
0.826 against 0.965, and lost 1.8 points to the trap fine-tuning); the head 0.570, predicted 0.5-0.8: right. A head
fitted on trap crops does not carry to photos, again (head (a) 0.357, BT6).

**Moth F1, not only balanced accuracy (owner, 2026-12-06: "The main numbers I am interested in are Europe and AMI
like images").** Balanced accuracy weighs moth recall and non-moth recall equally; western Europe holds 4.7 non-moths
per moth, so a false moth call weighs more there. Moth precision / recall / F1, his model against PF2's head with the
map's split: western Europe 0.921 / 0.913 / **0.917** against 0.844 / 0.967 / 0.901 (he misses 355 of 4,066 moths,
PF2 136; he calls 319 of 19,214 non-moths moths, PF2 725); north-eastern America 0.815 / 0.890 / 0.851 against
0.865 / 0.968 / **0.913**; Central America 0.961 / 0.835 / 0.893 against 0.967 / 0.940 / **0.954**. So in western
Europe his model is 1.6 points ahead on moth F1: PF2 finds more moths and makes twice his false moth calls. AMI's
western Europe holds UK frames and Danish frames, 448 of them from Flemming's traps (the 12 of Kim's sites), so it is
partly home ground for his model and for PK1's head; AMI-Traps gives no country per crop, so the two cannot be split
for the non-moths. The balanced-accuracy lead stated above overstated the European case.

**A moth threshold (owner, 2026-12-06: "Try a threshold but we would prefer to be more permissive and accept
non-moth as moth rather than rejecting moth").** Rule: a crop is a moth when the release's Lepidoptera probability
(kim17's Macros + Micros, after the gate and the map's split) is at least t, and then gets the larger of the two;
otherwise the best of the other 15 categories and Other. At t = 0.5 this is already a little more permissive than the
argmax over 17, which compares Macros or Micros alone with the rest. t is chosen on Kim's crops, each predicted by the
head fitted on the other two sites (the same folds as PK1), by moth F2, F_beta = (1 + beta^2) P R / (beta^2 P + R)
with beta = 2: recall counts four times as much as precision in the harmonic mean, the owner's preference; grid
0.05-0.95 by 0.05. AMI-Traps is not used to choose. **Prediction:** t below 0.5; on AMI-Traps' western Europe moth
recall rises from 0.967 to 0.975-0.99 and precision falls from 0.844 to 0.78-0.84; Kim's 16-category macro-F1 (mean
of 3 sites) moves by at most 0.5 point.

**Result (`moth_threshold.py`, 23:20).** On Kim's held-out sites (37 % moths) moth F2 is flat from t = 0.05 to 0.50
(0.9941-0.9952; argmax 0.9943) and peaks at **t = 0.25** (precision 0.986, recall 0.997; 16-category macro-F1 0.879,
unchanged). On AMI-Traps at t = 0.25 against the argmax: western Europe recall 0.967 -> 0.976, precision 0.844 ->
0.781, F2 0.939 -> 0.929; north-eastern America 0.968 -> 0.977, 0.865 -> 0.826, F2 0.945 -> 0.943; Central America
0.940 -> 0.958, 0.967 -> 0.954, F2 0.946 -> 0.957. **Scored:** t below 0.5, right; western Europe recall 0.975-0.99,
right (0.976); precision 0.78-0.84, right at the edge (0.781); Kim's macro-F1 within 0.5 point, right. But in
western Europe the threshold finds about 37 more of 4,066 moths for about 390 more false moth calls (1,114 against
725 of 19,214 non-moths), and lowers F2 there, the owner's own criterion: Kim's crops hold 37 % moths, AMI's western
Europe 17 %, so a threshold tuned at one prevalence does not carry to the other. **Decision proposed:** no threshold;
the argmax is already the permissive side (recall 0.967 against Kim's model's 0.913).

**Card review (owner, 2026-12-07, after the first upload).** Renamed `gmougeot/family-effnetv2s-v1` ("lepinet must
be removed here"; mini_trainer and lepinet appear only as references for the implementation and the notes). BioCLIP 2
was shown by Hugging Face as the model's paper (it reads an arXiv id in the README as the model's paper): the citation
is now the model's own, and BioCLIP 2 (for TreeOfLife-200M), Kim's dataset and paper, and AMI-Traps move to a References
list without arXiv ids. The card now says that `kim17` is the only part trained on human labels (MCC24's, called
"expert" before; the paper says its authors sorted the detections, so "labelled by the dataset's authors"),
that `kim17_map` is a fixed table, what trap vegetation is, and shows a diagram of the prediction pipelines (`pipeline.svg`, drawn by `pipeline_diagram.py`). Co-authors of the model's citation (owner): Asger Svenning, Kim Bjerge,
Toke T. Høye. The owner uploaded the renamed card on 2026-12-07 and asked the supervisor to run the next upload.

**What the release ships (decided here, the owner may overrule):** `kim17`, the gated head with the map's macro-micro
split, for trap crops (Kim's held-out sites 0.879, the margin framing); and `kim17_map`, the fixed map, for photos
(0.891 on ToL photos), both reported by `predict.py`, the card saying which to use when.

**Prediction, written before any data is selected.** With one padded view, family acc1 on the trap crops rises from
0.806 to 0.87-0.92: fine-tuning on the domain recovers most of the 9 points that the trap domain costs PF1 beyond its
6.4-point gap on moth photos, but not the capacity gap, and v2's labels (0.96 on traps) cap it. Labelled macro-F1 on
traps rises from 0.526 to 0.60-0.70. The test fold's family acc1 drops by at most 1 point if ToL photos stay in the
mix, more if they do not.

## The Pi's load (owner, 2026-12-04)

The owner will not test on a Pi for now; a peak night gives about 6,000 crops. Budget, if every crop is classified
during an 8 h night: 6,000 / (8 x 3,600 s) = 0.21 crops/s, so 4.8 s per crop. The workstation check (shared cores,
not a reference) timed V2-S fp32 at 45 ms per crop on one thread. Even if a Pi 5 core is 10 times slower (450 ms), a
peak night is 6,000 x 0.45 s = 45 min of one core, under a tenth of the night. So model size does not constrain the
choice: EfficientNetV2-S stays, and int8 is not needed for speed (it cost 0.6 points in the lepinet export), only if
memory or power ask for it. Not counted: the detector that produces the crops, which runs first on the same Pi. The
timing kit stays in `/data/au761367/lepinet/pi_family/latency/` for whenever a Pi is at hand.

