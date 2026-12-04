# What family-level model fits a Raspberry Pi 5?

**Kind:** subproject · **Status:** OPEN (2026-12-04): PF1's smoke ran at 1,348 img/s per B200, not the 4,200 I
estimated (full run about 56 B200-h, not 22); speed diagnosis running (mt, one 4-B200 job, about 2.4 B200-h). Pi side
settled without a Pi test: about 6,000 crops on a peak night leaves 4.8 s per crop, so EfficientNetV2-S fits.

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

## The Pi's load (owner, 2026-12-04)

The owner will not test on a Pi for now; a peak night gives about 6,000 crops. Budget, if every crop is classified
during an 8 h night: 6,000 / (8 x 3,600 s) = 0.21 crops/s, so 4.8 s per crop. The workstation check (shared cores,
not a reference) timed V2-S fp32 at 45 ms per crop on one thread. Even if a Pi 5 core is 10 times slower (450 ms), a
peak night is 6,000 x 0.45 s = 45 min of one core, under a tenth of the night. So model size does not constrain the
choice: EfficientNetV2-S stays, and int8 is not needed for speed (it cost 0.6 points in the lepinet export), only if
memory or power ask for it. Not counted: the detector that produces the crops, which runs first on the same Pi. The
timing kit stays in `/data/au761367/lepinet/pi_family/latency/` for whenever a Pi is at hand.

