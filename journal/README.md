# journal/ — one entry per question

Each entry asks one question, states a prediction before the result, and records the answer,
including dead ends. Files are named `YYYY-MM-DD-question.md` by the day the question was **opened**,
so `ls` shows the order things were asked. An entry is frozen once `RESOLVED`. Every entry declares
`**Kind:**` (research, subproject, infrastructure, incident) and `**Status:**`.

You do not read the journal front to back. Start from a finding in [`../RESULTS.md`](../RESULTS.md)
and follow its link here. Research entries are in this folder; side projects, cluster work and
incidents are in [`engineering/`](engineering/). The plan is [`../PLAN.md`](../PLAN.md).

## Research

| opened | question | answer |
|---|---|---|
| [07-16](2026-07-16-why-was-fastai-behind-mini-trainer.md) | Why was the new training loop 6 pt behind the old one? | Under-annealing; fixed, then overtaken (0.8976) |
| [07-17](2026-07-17-does-longtail-help.md) | Do oversampling or logit adjustment help the tail? | √-oversampling: 0.9148, the recipe; logit adjustment 0.9031 |
| [07-24](2026-07-24-bigger-everything.md) | Does a bigger backbone help? | ConvNeXtV2-L 0.9316, best in-distribution |
| [07-28](2026-07-28-flemming-generalization.md) | Does that model survive trap images? | No: 0.6950, a ~23 pt gap; the start of the pivot |
| [07-29](2026-07-29-the-reframe-directions.md) | What is the real bottleneck once heads are a null result? | Reliable prediction under shift, not accuracy (formerly `DIRECTIONS.md`) |
| [07-30](2026-07-30-domain-shift.md) | Does trap-like augmentation close the gap? (B1) | +4.0 pt under shift, only 17 % of the gap |
| [07-30](2026-07-30-marginal-supervision.md) | Does a loss on the marginals help? | Species unchanged; coarse levels up; +1.4 pt under shift |
| [07-30](2026-07-30-does-arcface-compose-with-marginalisation.md) | Do the single head and ArcFace compose? (A1, A2, A4) | Not on accuracy; open-set survives (AUROC 0.9068) |
| [07-31](2026-07-31-best-model-is-not-the-best-model.md) | Does the best in-distribution model deploy best? | No; later corrected by the scoring-rule entry |
| [08-01](2026-08-01-capacity-x-augmentation.md) | Do capacity and augmentation compose? (B4) | Better than additively on accuracy and shift |
| [08-01](2026-08-01-how-noisy-are-our-numbers.md) | How large is the run-to-run spread? (A5) | Species ~0.000; noise grows as class count falls |
| [08-01](2026-08-01-the-scoring-rule-was-the-bug.md) | Is the 198 M open-set loss in the model or the rule? (E2) | The rule: max-softmax beats max-logit by 6-7.6 pt |
| [08-01](2026-08-01-marginalisation-is-not-argmax-consistent.md) | Is marginalisation "consistent by construction"? | No; it is probabilistically coherent, not argmax-consistent |
| [08-01](2026-08-01-imbalance-methods-bench.md) | Do long-tail methods beat √-oversampling? (L0-L5) | They trade shift robustness for accuracy; cRT removes the trade |
| [08-02](2026-08-02-the-shifted-benchmark-is-also-the-adaptation-set.md) | Can self-training be scored on the trap benchmark? | No; built leak-free `probe` splits instead |
| [08-02](2026-08-02-f1-flagship.md) | Does composing every win at 198 M beat B4? (F1) | No; identical on species and shift |
| [08-03](2026-08-03-macro-f1-does-not-decompose.md) | Why do two benchmarks on the same images disagree? | Macro-F1 does not decompose over subsets |
| [08-03](2026-08-03-b3-self-training.md) | Does self-training on trap images help? (B3) | Yes, the largest lever: +4.58 probe |
| [08-04](2026-08-04-replication-sweep.md) | How much trap data? (B3rep) | Optimum at 11x, 2.6 % of training rows: probe 0.7706 |
| [08-05](2026-08-05-label-budget.md) | What would real labels have bought? (T1) | +2.14 at 1x, +1.01 at 11x, but replicated they lose the gain on unseen species |
| [08-05](2026-08-05-scaling-the-head.md) | How to reach 1 M species? (H) | No trained head works; centroids at inference, plus a data floor |
| [08-06](2026-08-06-adaptation-is-mostly-a-classifier-problem.md) | Does adaptation need the representation? (T2) | No: the classifier alone gets 83 % |
| [08-06](2026-08-06-the-arcface-open-set-claim-was-a-rule-comparison.md) | Is the 31-pt open-set gain real? | No, retracted: 0.78 pt best-vs-best |
| [08-06](2026-08-06-f2-capstone.md) | Do the classifier-stage findings compose? (F2, F3, G1, G2) | Yes: in-dist 0.9081, probe 0.7541 at 20 M |
| [08-08](2026-08-08-self-training-does-not-iterate.md) | Does a second self-training round help? (R) | Yes, with no confidence gate and balanced classes |
| [08-08](2026-08-08-is-novelty-monotone-or-just-rare.md) | Is novelty graded by distance, or by rarity? (C3b) | By distance |
| [08-09](2026-08-09-can-centroids-be-trained-against.md) | Can a head train against centroids alone? (H4) | No: −4.63 pt |
| [08-10](2026-08-10-balance-is-oversampling-and-it-does-not-scale.md) | Does balanced replication survive 10x scale? (G3, B10) | Its effect shrinks with capacity |
| [08-24](2026-08-24-does-the-recipe-need-our-backbone.md) | Does the recipe work on any strong encoder? (P1) | Not frozen: BioCLIP-2 is 11 pt behind |
| [08-26](2026-08-26-bioclip2-has-seen-two-thirds-of-our-test-fold.md) | How much of our data is inside BioCLIP-2's training set? | 65 % of images, two thirds of the test fold |
| [08-26](2026-08-26-the-clip-projection-does-not-hurt-us.md) | Is the 768-d embedding cache usable? | Yes |
| [08-27](2026-08-27-the-noise-floor-does-not-transfer-across-training-regimes.md) | Does G3's result reproduce? (G3b) | No: identical runs 3.74 pt apart; two claims retracted |
| [08-27](2026-08-27-tol-extra-data-is-almost-all-head.md) | How much usable data does TreeOfLife add for Lepidoptera? | 1.2x, almost all in common species |
| [08-27](2026-08-27-tol-at-our-policy-and-the-head-scaling-problem.md) | How big is TreeOfLife under our data policy? | 88 M images, ~185 k true species; the head fits |
| [08-28](2026-08-28-fine-tuned-bioclip2-beats-us-and-the-head-hurts.md) | Fine-tuned BioCLIP-2; is our head cap right? (P3, P4, L7) | It beats us by 1.25; capping at 1,000 helps shift |
| [08-28](2026-08-28-frozen-adaptation-only-works-on-your-own-trunk.md) | Was P4's deficit real? (P5, P5b) | No: unfrozen, BioCLIP-2 ties B8 |
| [08-28](2026-08-28-two-directions-checklists-and-our-objective-on-tol.md) | Checklists at inference; our objective on TreeOfLife (K1, W1, W2) | Design; K1 resolved separately, W open |
| [08-28](2026-08-28-a-regional-checklist-helps-the-user-and-hurts-the-tail.md) | What is a regional checklist worth? (K1) | +5 pt accuracy, −1.7 pt macro-F1 on probe |
| [08-28](2026-08-28-two-tied-models-differ-by-17-points-in-deployment.md) | B8 vs P5 under abstention (O1) | Tied on accuracy, 17 pt apart on useful answers |
| [10-01](2026-10-01-what-the-blocked-servers-cost.md) | What do servers that refuse us cost? (W1) | 23 % of the selection, mostly herbaria |
| [10-02](2026-10-02-is-the-deployment-gap-a-readout-artefact.md) | Is B8 vs P5's 17-pt deployment gap real? (O3) | No: a rank-blind metric; B8 names species more often, P5 answers more often |
| [10-01](2026-10-01-does-seeing-the-whole-tree-teach-a-model-what-it-does-not-know.md) | Does training on the whole tree help open-set and shift? (W3) | **OPEN**, waits for the download |
| [10-09](2026-10-09-two-organisms-in-one-picture.md) | Two organisms in one picture: what should a whole-tree model say? (S1) | **OPEN**, design |
| [10-12](2026-10-12-do-trap-moths-leak-across-nights.md) | Does the trap adapt/probe split leak individual moths across nights? | Barely: 13 of 15,200 probe crops; macro-F1 moves <= 0.0003 |
| [10-12](2026-10-12-self-training-on-a-trap-it-never-saw.md) | Does self-training help at a trap, or a site, it never saw? (X1, X2) | Accuracy transfers to a new trap, the rare tail does not (macro-F1 keeps 64 %, a new site 23 %) |
| [10-21](2026-10-21-self-training-on-european-traps.md) | Does self-training on traps across Europe beat our Danish traps? (U) | **OPEN**, design; waits for the crop pool |
| [10-22](2026-10-22-why-the-trap-scores-of-the-two-drafts-differ.md) | Why does the colleague's draft score trap images so much lower? | The metric: mini_metrics averages over predicted-only species too (1,271 for B1): 0.6923 becomes 0.1544 |
| [10-22](2026-10-22-rescoring-in-the-mini-metrics-convention.md) | What do our results say in mini_metrics' current convention? | **RESOLVED** 2026-10-23: in-distribution unchanged; on traps self-training's gain triples, real labels and the checklist overtake it (+10 to +35), the dose optimum survives only on held-out species |
| [10-23](2026-10-23-does-the-model-know-when-a-trap-image-is-too-poor.md) | On trap images, does the model back off when the image is poor, and notice a new species? (N) | **RESOLVED**: backs off on blurry crops (species answers 91 to 65 %); an unseen species of a known genus is barely detected (AUROC 0.566) and 38 % of its crops get a confident wrong name; out-of-vocabulary species lose 6-8 points (B8 0.857, P5 0.835) |
| [10-23](2026-10-23-what-is-the-best-back-off-policy.md) | What is the best back-off policy, independent of moths and traps? (Q) | **OPEN** (Pl@ntNet pending): no rule wins everywhere; expected utility wins in-distribution and for the plain head, the greedy per-rank policy on traps for margin heads |
| [10-23](2026-10-23-which-recipe-does-the-merged-paper-rerun.md) | Which recipe does the merged paper rerun? (decision sheet) | **RESOLVED** (2026-11-09): one recipe, cross-entropy, uniform sampling, no floor; rebalancing for heavy tails only |
| [11-03](2026-11-03-the-training-labels-inherit-gbif-backbone-errors.md) | Are the training labels right? | No: 163 mixed classes and 281 duplicated, from the legacy GBIF Backbone. **OPEN**: correction after the paper |
| [11-07](2026-11-07-can-augmentation-and-tta-be-the-generic-adaptation-method.md) | Can broad augmentation, longer training and TTA adapt to any dataset without target images? | **OPEN**, 4 runs at Otto's schedule (V2-S geo, geo+trap, TrivialAugmentWide; Otto + geo), TTA per view |
| [11-07](2026-11-07-where-do-our-models-stand-on-public-benchmarks.md) | Where do our models stand on public benchmarks (AMI-Traps, iNat21 Lepidoptera, Rare Species)? | **OPEN**, plan and predictions; downloads await the owner |
| [11-08](2026-11-08-does-a-margin-objective-make-a-better-pretrained-biodiversity-model.md) | Does a cosine-margin objective make a better pretrained biodiversity model? | **OPEN**, design; after the paper. Prerequisite found: a rank shift in the ToL labels |
| [11-13](2026-11-13-beyond-scaling-what-would-make-a-better-biodiversity-backbone.md) | Beyond scaling what works, what would make a better classifier and backbone? | **OPEN**: six routes; eighteen checks. 87 % of trap errors name a species absent from the traps. A regional list and an estimated site prior, with no training, bring a model that never saw a trap within 1.5 (V2-S) and 0.6 (DINOv3) calibrated points of its self-trained twin (tta3bm); with the list on both, self-training is worth +5.8 and +2.2, not +13 to +22; 76-78 % of the crops it repairs are the prior's; only the small backbone also learned to read trap crops. An unseen observer doubles the error rate for every model; marginal supervision makes congeners neighbours (54 to 69-74 %); N2's unseen trap species was a duplicated class. The first ToL model, frozen, is a better encoder than BioCLIP-2 (Rare Species, held-out taxa, moths); its moth head trails the specialist through label space, resolution and confidence. OT6 (Otto without pseudo-labels) confirms it on the production recipe: same prior on both, self-training worth 1-3 calibrated points. Fine-tuned with the moth recipe (TL4) the ToL trunk loses its generality (Rare Species 5-shot 79 to 31) and gains nothing on traps. Frozen with a moth head (TL8), gated labels give the head what they gave OT3, but it stays 5 points under Otto |
| [11-17](2026-11-17-should-the-species-floor-go-now-that-coarse-ranks-are-supervised.md) | Should the 50-image species floor go, now that genus and family are supervised? | **OPEN**: Lepidoptera +29-38 k species, +6 % images; ToL on disk +4-8 k species, +0.1 % images, catalog 599 k species 99 % undownloaded; C3's unseen set is these species; coarse-only supervision recommended |
| [11-19](2026-11-19-what-the-tree-of-life-model-is-for.md) | What is the Tree of Life model for? | **OPEN**: a step back. About 2 % of BioCLIP-2's training compute, level or above as a frozen embedding; nearest species a congener 84.5 % (BioCLIP-2 79.3) but families flatter; the cosine head is sound at 190 k classes with one dead zone (0.9 % of targets on the clamp floor); a ladder TL8-TL10 from the generalist towards a model that beats Otto (TL8 approved); the next ToL run: 10 passes, one factor, not 30; MixRes: crop-size check first |
| [11-19](2026-11-19-does-the-cosine-heads-clamp-floor-cost-accuracy.md) | Does the cosine head's clamp floor cost accuracy, and does the fix train as well? | **RESOLVED (11-20): the fix trains worse** (V2-S test fold -1.0, top-1 -0.5; at 190 k top-1 -1.1); the floor is a learned per-species gate, a useful non-linearity; the next ToL run keeps the current head. With the learned magnitude before the clamp, 78 % of tol_full's (image, class) pairs sit on a flat floor; the true class sits there for 0.88 % of images (4.7 % of errors, no gradient to recover); none in the pilot. Fix: magnitude after the transform; tested as CF on V2-S before the next ToL run |
| [11-20](2026-11-20-can-one-frozen-trunk-with-specialisation-heads-stand-in-for-specialist-models.md) | Can one frozen trunk with specialisation heads stand in for specialist models? | **OPEN**: paper B's new story (owner, 2026-11-20). Claims C1 cost (about 2 % of BioCLIP-2's compute), C2 BioCLIP-2's benchmarks (Rare Species only so far), C3 AMI order and species with one trunk and two heads, C4 iWildCam and plants, C5 the gap is bias and confidence (Z23); work and predictions before any result |
| [11-24](2026-11-24-should-the-cosine-heads-scale-and-bias-be-learned.md) | Should the cosine head's per-class scale and bias be learned or frozen? (J1) | **RESOLVED** (by J4, 11-26): learned, without the leaky ReLU; with it, the learned scale turns the rows into anti-prototypes and costs the embedding (J1-J3); frozen -1.6 species F1 with sqrt oversampling |
| [11-26](2026-11-26-can-one-model-have-a-clean-embedding-and-the-learned-heads-f1.md) | Can one model have a clean embedding and the learned head's F1? (J4) | **RESOLVED**: mostly yes; the learned head without the leaky ReLU (J4b) has the best species F1 (0.903, +0.7), prototype rows, the best open set (0.933) and 40-100 % of the frozen embedding's lead back; reading the pooled trunk feature does not help (J4f); owner decides the ToL head |
| [11-27](2026-11-27-does-oversampling-on-shards-lose-most-of-its-gain.md) | Does oversampling on mini_trainer's shards lose most of its gain? | **RESOLVED**: no; the 1.5-point gap to V0BU was the scoring convention (line 1 counts predicted-only classes at F1 0); scored alike, V0BU 0.9132, ctl-os 0.9103, J4b 0.9152; spreading the shard loader's repeats gains a free +0.25 (Y) |
| [12-01](2026-12-01-why-does-tol-v2-trail-v1-on-bioclip-2s-benchmarks.md) | Why does ToL v2 trail v1 on BioCLIP-2's benchmarks? | **RESOLVED**: at E18 the unfinished schedule; the final v2 is level with v1 (5-shot 77.9 / 78.0); its deficits on Plankton, PlantVillage and NeWT context come from training, not the backbone (untrained ViT-L starts higher) |
| [12-02](2026-12-02-can-untrained-features-restore-what-species-training-cost.md) | Can untrained features restore what species training cost? | **RESOLVED**: yes with a trained classifier (NeWT 86.5 to 88.2, context 69.8 to 87.0), no for nearest-mean few-shot (5-shot 77.9 to 75.8) |
| [12-02](2026-12-02-why-does-v2s-linear-order-head-trail-v1s.md) | Why does v2's linear order head trail v1's? | **RESOLVED**: the 1.4-point gap is Vegetation (v2 reads leaves as moths), lost in training (the untrained ViT-L matches v1, 0.879); v2 joined with the untrained ViT-L gives 0.893, the best order head |
| [12-02](2026-12-02-how-far-down-the-tree-can-tol-v2-answer-at-95-percent.md) | How far down the tree can ToL v2 answer at 95 % precision? | **RESOLVED**: tol256 test 75.0 % at species, 95.2 % correct where answered; Flemming's traps 64 % at species at 85 %, 88 % overall; per taxon answers 4.6 points fewer at species than one threshold per rank |
| [12-03](2026-12-03-what-family-model-fits-a-raspberry-pi-5.md) | What family-level model fits a Raspberry Pi 5? | **OPEN**: PF1 (EfficientNetV2-S, 5 epochs, 3,060 families) trails v2 by 12 points on the test fold and 15 on traps; PF2 (PF1 fine-tuned on AMI trap crops labelled by v2) reaches 0.922 on traps against v2's 0.951, and 0.846 macro-F1 on Kim's 16 (joined head 0.893), losing 1.8 points to PF1 on ToL's test fold (82.6). Released 2026-12-07 as gmougeot/family-effnetv2s-v1, with a head for Kim's 16 (0.879) |
| [12-04](2026-12-04-does-weight-interpolation-keep-v2s-accuracy-and-recover-its-generality.md) | Does weight interpolation keep ToL v2's accuracy and recover its generality? | **RESOLVED**: no. WI1's trunks at alpha 0.25 / 0.5 / 0.75 are worse than both ends (5-shot 26.0 / 11.1 / 17.3 vs 52.9 and 78.3; NeWT context too): a barrier between DINOv3 and v2; closed for now, alpha 0.9 not run |
| [12-06](2026-12-06-does-summing-probabilities-up-the-tree-favour-taxa-with-many-species.md) | Does summing probabilities up the tree favour taxa with many species? | **RESOLVED**: slightly (top genus outside the top species' genus for 1.19 % of test images, usually the larger genus), and the sum is right more often there than the top species' lineage; ERDA's order row is another model |

## Engineering: side projects, cluster work, incidents

| opened | kind | what |
|---|---|---|
| [07-16](engineering/2026-07-16-gpu-hang.md) | incident | the training box hard-hung overnight (hardware) |
| [07-16](engineering/2026-07-16-venv-uv-sync-incident.md) | incident | `uv sync` broke torch: never run it here |
| [07-17](engineering/2026-07-17-ucloud-benchmark-oom.md) | infrastructure | UCloud jobs OOM-ing: dataloader workers |
| [07-18](engineering/2026-07-18-ucloud-throughput.md) | infrastructure | making the B200 fast: decode-bound |
| [07-18](engineering/2026-07-18-autoregressive-fp16-instability.md) | incident | the autoregressive head trained broken: fp16 overflow |
| [07-20](engineering/2026-07-20-lepi-app-compression.md) | subproject | export, quantisation and calibration for a browser |
| [07-24](engineering/2026-07-24-src-lepinet-baseline-port.md) | subproject | the clean `src/lepinet` package reproduces 0.9148 |
| [07-25](engineering/2026-07-25-teacher-student-app-bridge.md) | subproject | distillation and the one-command bundle (A3, A6, D2) |
| [07-30](engineering/2026-07-30-ucloud-queue-daemon.md) | incident | the UCloud queue only advances when something ticks it |
| [08-06](engineering/2026-08-06-the-cosine-head-is-not-unit-norm.md) | incident | the cosine head's rows are not unit-norm: fastai's optimiser setup trains the "frozen" per-class scale and bias (resolved 2026-11-03) |
| [08-24](engineering/2026-08-24-work-storage-degraded.md) | incident | training stalled: `/work` read latency collapsed |
| [09-29](engineering/2026-09-29-public-hf-release.md) | subproject | public release of P5, B8, B3rep5x on Hugging Face |
| [09-30](engineering/2026-09-30-full-fold-and-p5-resize.md) | subproject | P5's published preprocessing fixed |
| [10-01](engineering/2026-10-01-the-crawl-that-spent-58-percent-of-the-cpu-budget.md) | incident | a crawler spent 58 % of the CPU budget |
| [10-01](engineering/2026-10-01-the-crawl-resized-the-wrong-side.md) | incident | the ToL crawl stored the wrong side; a deadlock froze it (**OPEN**: re-crawl running) |
| [10-21](engineering/2026-10-21-sharing-the-tol-crawl.md) | infrastructure | the ToL crawl shared as `/data/datasets/tol256` with ToL's per-image metadata; a sharded audit after oomd killed tmux |
| [11-03](engineering/2026-11-03-moving-the-recipe-into-mini-trainer.md) | subproject | one code base: lepinet's recipe and findings move into mini_trainer, parity first (**OPEN**); at 20 M the optimiser was AdamW (Muon touches no conv weight) |
| [11-05](engineering/2026-11-05-the-frozen-stages-were-not-frozen.md) | incident | every conv-backbone "frozen trunk" stage trained the whole network (L4, T2, F2, the G series); BioCLIP-2's held (**OPEN**: cRT and classifier-only adaptation rerun in mini_trainer) |
| [11-07](engineering/2026-11-07-otto-a-production-model-for-ami-traps.md) | subproject | Otto, the production model for AMI traps: BioCLIP-2, self-training with an ensemble teacher, site folds, and a comparison with Meghan and Nemo on crops none has seen (**OPEN**) |
| [11-11](engineering/2026-11-11-onestop-nemo-against-mila-on-invasive-species.md) | subproject | OneStop: Nemo against MILA's UK & Denmark classifier on recent GBIF photos of invasive insects, per Living Lab list (**RESOLVED**: Nemo 0.52 vs MILA 0.34 macro accuracy; Otto 0.55, internal) |
| [11-19](engineering/2026-11-19-can-the-tree-of-life-model-ship-as-a-trunk-and-heads-in-a-few-commands.md) | subproject | Can the Tree of Life model ship as a trunk and heads, safetensors for release and ONNX for deployment, in a few commands? lepinet's export lessons audited against mini_trainer; `mt_release` (export, verify, package-hf) built and run on tol_full and TL4 (**OPEN**) |
| [11-30](engineering/2026-11-30-labelling-the-ami-erda-detections-at-order-level.md) | subproject | AMI ERDA detections labelled at order level with ToL v2: about 4-6 B200 hours for 12.2 M crops; the outside-the-16 rule sends small midges to Other, so the rule for Other awaits the owner (**OPEN**) |
| [12-04](engineering/2026-12-04-why-agents-kept-missing-key-information.md) | infrastructure | why agents kept missing key information: a stale manual, knowledge split across two accounts' private memories, entry points too long to read; now one tool-neutral `AGENTS.md`, budgets in doc health, the memory cap through `BASH_ENV` (**RESOLVED**) |
| [12-04](engineering/2026-12-04-how-should-parallel-agent-sessions-talk-to-each-other.md) | infrastructure | how parallel agent sessions talk: the agent board (`.agents/board.py`), plain-file threads read by the receiver, notified by hooks during and at the end of a turn and by a checked tmux nudge when idle (**RESOLVED**) |
