# PLAN — what we are doing now

**Kind:** living · **Last updated:** 2026-12-07 · **Supersedes:** [2026-07-28-landscape-and-plan](archive/journal/engineering/2026-07-28-landscape-and-plan.md)

The one file about *today*. Experiment IDs resolve in [`RESULTS.md`](RESULTS.md); reasons are in
the linked journal entries; older versions of this file are in git history.

**Budget, checked by `tests/test_doc_health.py`:** this file stays under 20,000 characters and no
line over 1,200. A row says what, state, next and a link; the story of a run goes in its journal
entry, its numbers in its RESULTS row. The last long version (every run's history, to 2026-12-04)
is [archived](archive/plan/PLAN-2026-12-04-before-trim.md).

## 0. The focus: one code base, mini_trainer

Owner, 2026-11-03: training moves to mini_trainer (Asger maintains it); lepinet runs in parallel for
a while. The mini_trainer session (tmux `mt`) does the work on branch `feature/lepinet-integration`,
supervised from here. [[2026-11-03-moving-the-recipe-into-mini-trainer]]

| phase | what | state |
|---|---|---|
| 0 | parity audit, component by component | done 2026-11-03: every CPU check exact |
| 1 | port the recipe as opt-in pieces; gate: test F1 within 0.003 at every rank for I, BU and F | done 2026-11-04 (V1, V2: within 0.0025; V2T: loop 1.185x lepinet's) |
| 2 | the methods: F head, frozen-backbone stages, self-training, trap augmentation, image cap, the trap evaluation | started 2026-11-04 |
| 3 | settle the recipe by single-factor runs, then the new baseline on MT's test set (12,632 species) | anchors done (V0F, V0BU); cross-entropy stays against EMLA (VS); no grid (owner, 2026-11-04) |
| 4-6 | paper reruns; Nemo re-scored on the reconciled Flemming export; the third production model | reruns scored as they land (RESULTS V*, row Campaign below) |

## 0b. Otto, the production model for AMI traps (owner, 2026-11-07)

On free GPUs, after the paper's jobs. [[2026-11-07-otto-a-production-model-for-ami-traps]]

| step | what | state |
|---|---|---|
| 1-4b | schedule, augmentation, BioCLIP-2 in mini_trainer, candidate, site folds, two label rounds | done (RESULTS OT, OT1-OT5): 10 epochs, trap aug off; OT3 best; label rounds saturated |
| 4c | OT6 control: OT3's recipe without pseudo-labels | done: calibrated probe 0.700 against OT3's 0.749; probe-HO level. **OT3 is Otto** (owner, 2026-11-16) |
| 5 | comparison with Meghan (MAMBO_v2) and Nemo (MAMBO_v3), with and without the north_europe list and TTA | next |
| 6 | release through mini_trainer's release path, int8 and fp16, regional lists | after 5 |

Side request done (2026-11-11): OneStop figure, `data/onestop/onestop_per_list.png`. [[2026-11-11-onestop-nemo-against-mila-on-invasive-species]]

## 1. Two papers (owner, 2026-11-10: the merged paper is split)

Merge Desk pieces are tagged `[A]`, `[B]` or `[A+B]` in their title: [Merge Desk](https://claude.ai/artifact/KFNuRZrWnf39pLdUwvPyTP).
Numbers per piece: `/data/au761367/paper_numbers/NN.md`. Decisions: [[2026-10-23-which-recipe-does-the-merged-paper-rerun]].

### Paper A: hierarchical heads and metrics (Asger leads, his Overleaf draft)

Our pieces for it: 01, 02, 09, 10, 11, 12, 13, 16, 19, 22.

**Owner**
- [ ] Send the memo; agree with Asger: split, author order, deadline.
- [ ] Decide with Asger the one head grid (his EMLA runs, or the three-seed campaign) and EMLA's status.
- [ ] In Overleaf: delete the old self-training section (stale, moves to B) and the open-set TODO in Global Lepidoptera.
- [ ] Hand over the A pieces (paste, or let Asger paste) once the grid is decided.
- [ ] Verify the citations written from memory in A's pieces (Ren 2020, Menon 2021, Deng 2012, AMI hardware).

**Agent**
- [ ] If Asger keeps his grid: recompute the A pieces' analyses on his runs (13, 19, 22, 12; mini_metrics pipeline shared).
- [ ] Draft for Asger on request: results text around his figures, the hierarchy discussion.

### Paper B: species classifiers under domain shift (owner leads; base: our pieces and `paper/DRAFT.md`)

**Frame (owner, 2026-11-20; deadline 2027, story first):** one frozen generalist (the ToL trunk, about 2 % of
BioCLIP-2's compute) plus specialisation techniques (regional list, estimated prior, gated labels on a head, TTA,
open-set scoring, abstention) against fine-tuning (Otto) as the reference, and fine-tuning's cost to generality
(Z21). Claims C1-C5 and their predictions: [[2026-11-20-can-one-frozen-trunk-with-specialisation-heads-stand-in-for-specialist-models]].

**ToL v2, the bundle, is trained** (bsp4-run, finished 2026-12-01, about 89 h on 4 B200; gates 1-4 passed): ViT-L,
sqrt oversampling with `shard_draw_order: spread`, J4b's head, 15 passes. Test fold labelled macro 0.9036 against
tol-full's 0.8833 (RESULTS TL13); BioCLIP-2's suite BS5-BS7; traps TL14-TL16. How its recipe was chosen: TL12
(augmentation kept), J1-J4 (the head) [[2026-11-26-can-one-model-have-a-clean-embedding-and-the-learned-heads-f1]],
Y (draw order, and the scoring mismatch that stopped the first launch) [[2026-11-27-does-oversampling-on-shards-lose-most-of-its-gain]].

Decisions still in force: `compile: true` is safe and the next ViT-L run uses it (RESULTS VA; supervisor under the
owner's delegation, 2026-12-01). Open: calibration under shift is worse for both J4 arms (temperature scaling to test).

Pieces: 03, 04, 05, 07, 08, 14, 15, 17, 18, 20, 23 (plus 01, 02, 10, 11 shared).

**Agent**
- [ ] Outline and standalone LaTeX draft (intro, methods, results, discussion) from the pieces.
- [ ] Add: test-time augmentation (VY), TrivialAugmentWide (AG), AMI-Traps as a second, public shift set (PB), the label-noise paragraph.
- [ ] One external adaptation baseline (test-time adaptation or a FixMatch-style method): GPU, to plan.
- [ ] Full draft: deadline moved to 2027 (owner, 2026-11-20); the new story's evidence first.
- [ ] C3 order half: tol_full on Kim Bjerge's broad-taxon dataset (Zenodo 15105293), zero-training and a head on the frozen trunk (BT1; order heads BT6-BT10).
- [ ] C2: BioCLIP-2's suite, sized and downloaded where no account is needed; the benchmark button `dev/116` scores any release (BS5-BS7). Zero-shot is reported as the head's rows for in-vocabulary taxa (CLAUDE.md).
- [ ] C4: iWildCam and Pl@ntNet-300K after C2 and C3.

**Owner**
- [ ] Target venue; author list.
- [ ] A word with Asger: Pl@ntNet-300K, his specialists as C4's plant reference (agreed 2026-11-20).

## 2. Running now

| ID | what | state | next |
|---|---|---|---|
| **Campaign** | the paper reruns on mini_trainer, run by `mt` (journal: the campaign table) | scored so far: RESULTS VB0, VP, VS, VC, VT, VO, VA. `dev/100` scores finished outputs into `data/campaign/summary.md`. **This row was last restated on 2026-11-08**: the seeds 43/44, DINOv3 grid, shift block and c-crt-t2 submissions are tracked in mt's campaign table | ask mt for the row's current state |
| **PF1** | family-level ToL model for a Raspberry Pi 5 (owner, 2026-12-04): v2's config on EfficientNetV2-S, 5 epochs, family leaf, trap-visible families (RESULTS PF1) | code on feature/lepinet-integration (ba843f8); **pf1-smoke 12492684 stopped by the stop rule**: 5,392 img/s on 4 B200, so the full run is about 56 B200-h (14.1 h), not 22 | **pf1diag: SyncBatchNorm is the slowdown** (one GPU without DDP 4,186 img/s, 4-GPU DDP 1,573 per rank); **owner GO 2026-12-05**; mt 15487c2 adds `sync_batchnorm` (default True); **pf1-run 12494038 done** (training 6.54 h at 11,300 img/s): test family acc1 84.42, macro-F1 0.708, order 90.01, open-set AUROC 0.856; export verified; against v2 on the same rows 84.42 vs 96.46 family acc1, 0.708 vs 0.881 labelled macro-F1 (predicted 2-5 points: wrong); ImageNet start confirmed; trap crops tta3bm 0.808 vs v2 0.960 (predicted 0.91-0.95: wrong); one 25 % padded view 0.806 on traps (+10, as three views), still 15 behind v2 (6.4 on moth test photos); next, owner: v2 on the Pi (960 ms per crop on a workstation core, Pi untested) or a new student; Pi budget 4.8 s per crop (no Pi test for now) [[2026-12-03-what-family-model-fits-a-raspberry-pi-5]] |
| **PF2** | PF1 fine-tuned on AMI ERDA trap crops with v2's confident family as the label (owner GO 2026-12-06, option B); a deliberate bundle (trap crops + Other + trap vegetation); padded view at evaluation | **pf2-data, pf2-train done** (369,891 AMI crops; 1 h 22 min on a MIG slice); **e-pf2 12494310: traps 0.922 one padded view (v2 0.951), Kim's 16 mean macro-F1 0.846 (joined head 0.893); test fold 0.826 (PF1 0.844, v2 0.965); e-pf2 done; **release GO (owner 2026-12-06): built and checked (/data/au761367/lepinet/hf_pf2_stage); RELEASED 2026-12-07 (gmougeot/family-effnetv2s-v1): kim17 (PK1's head, Lepidoptera split by the map: 0.879) for traps, kim17_map for photos (PK2); no moth cut (PK3)**: confident labels only, no size cut, Other and trap vegetation classes (3,062 families), duplicates collapsed, caps 200 per night / 10,000 per family / 15,000 Other and vegetation, avjf_denmark out (Flemming's and Kim's 12 traps), 1:1 ToL replay, about 1 B200-h on MIG; then a public HF release with a family-to-Kim matrix | counts per filter step and a cost estimate to the owner before any GPU; predicted trap acc1 0.806 -> 0.87-0.92 [[2026-12-03-what-family-model-fits-a-raspberry-pi-5]] |
| **W1** | TreeOfLife-200M at short side 256 on the workstation, shared as `/data/datasets/tol256` (65.2 M images) | crawl done; `retry3/` (9 servers, 72 h cap) | upload re-planned (1,053 shards), paused on storage ([share](journal/engineering/2026-10-21-sharing-the-tol-crawl.md)) |

**Done since 2026-11-30** (details in the RESULTS rows and journal entries):
- **TL16**, ToL v2's frozen trunk with a new moth head: does not replace the specialist on traps (a1 probe 0.669 against OT6's 0.700); cached embeddings make head tests minutes.
- **AMI ERDA labelled and uploaded** (2026-12-03, owner's OK): 10,994,003 detections, three rows each (order, species, confident rank); `dev/124`, RESULTS BT9-BT11 ([journal](journal/engineering/2026-11-30-labelling-the-ami-erda-detections-at-order-level.md)). Back-off thresholds: [[2026-12-02-how-far-down-the-tree-can-tol-v2-answer-at-95-percent]].
- **Order classifier v2** (`dev/123`): Kim's 16 label strings and ids kept word for word, plus Other. The blur rule (`edge` at 64 px) stays unused until the owner reviews examples.
- **Training speed** (mt): `compile: true` x1.9 on ViT-L with equal numerics (RESULTS VA); EfficientNetV2-S is CPU-launch-bound (CUDA graphs x1.23, batch 256 x1.75).
- **v1 against v2 on BioCLIP-2's tasks**: v2's deficits come from its training, not its backbone (BS6, BS7) [[2026-12-01-why-does-tol-v2-trail-v1-on-bioclip-2s-benchmarks]].

Storage: `global_lepi/images` (6,329,995 files) duplicates the shards; it stays until a file-by-file comparison
with the shards' index, then the owner removes it.

## 3. Backlog, in order

| ID | work | cost | why |
|---|---|---|---|
| AG | broad augmentation + TTA as a generic adaptation method (owner, 2026-11-07): 4 runs on V2-S BU 384x10 (geometric, geometric + trap, TrivialAugmentWide) and Otto + geometric | ~75 B200 h | ships in mini_trainer if it keeps the test fold. [[2026-11-07-can-augmentation-and-tta-be-the-generic-adaptation-method]] |
| TAX | **after the paper (owner):** correct the training labels, `.venv/bin/python dev/101_colxr_relabel.py apply --upload` (built, trial-run 2026-11-08); measure, then retrain production models | CPU first | 163 mixed and 281 duplicated classes from legacy GBIF Backbone errors. [[2026-11-03-the-training-labels-inherit-gbif-backbone-errors]] |
| PB | public benchmarks after Otto: iNat21 Lepidoptera val, Rare Species and its probe suite, AMI-Traps first; Otto, P5, Nemo, Meghan, BioCLIP-2 | eval only, under 1 GPU-h, ~29 GB | places our numbers next to published ones. [[2026-11-07-where-do-our-models-stand-on-public-benchmarks]] |
| Q | the back-off policy on Pl@ntNet (Lepidoptera and traps done) | CPU; needs `dev/097 --plantnet` predictions | does the ranking hold for another kingdom? [[2026-10-23-what-is-the-best-back-off-policy]] |
| U | self-training on EU trap crops (>50 M) | 4-7 runs at 20 M | the largest lever, without copies. [[2026-10-21-self-training-on-european-traps]] |
| ME | after the paper, TF and TAX: a cosine-margin objective against contrastive training on ToL-65M, same images and backbone | hundreds of B200-h per arm | is the objective what a better encoder needs? [[2026-11-08-does-a-margin-objective-make-a-better-pretrained-biodiversity-model]] |
| TL9 | gentle fine-tune of the ToL trunk (route 5) | on hold (owner, 2026-11-20) | the next rung after TL8. [[2026-11-19-what-the-tree-of-life-model-is-for]] |
| RL | ToL release path (`mt_release`), built, verified and merged at 9eb4df2; ToL v2 to a private Hugging Face repo (owner, 2026-12-04: org AU-ECOS, DINOv3 License + non-commercial request) AU-ECOS/tol-v2, minimal (owner): the model, a filter by taxon list, other tricks on request (`dev/131`'s `specialise.py` checked, not shipped) | **uploaded 2026-12-04, private, tag v2.0** (mt 569a727: `restrict`/`--taxa`, folders, `--csv`, batching); next: the colleague's requests; open: int8, public release | [[2026-11-19-can-the-tree-of-life-model-ship-as-a-trunk-and-heads-in-a-few-commands]] |
| GS | global_lepi as shards, uploaded and verified (`/12383016/global_lepi_shards-v1`) | left: a one-epoch check against a staged run (on hold, owner) | stops idle GPUs at job start |
| FL | the 50-image species floor now that coarse ranks are supervised | counted; owner to decide (recommended: coarse-only supervision, one run) | [[2026-11-17-should-the-species-floor-go-now-that-coarse-ranks-are-supervised]] |
| Z | routes beyond scaling. **Owner to choose:** paper B's baseline against the regional list (with and without an estimated prior); more seeds of `v2s_bu_st26`; a labelled trap set from another country; routes 2, 5, 6 | workstation so far | most of self-training's probe gain is a fauna prior (finding 4b). [[2026-11-13-beyond-scaling-what-would-make-a-better-biodiversity-backbone]] |
| S1a | two organisms in one picture: composites through B8 and P5; does open-set flag them? | workstation GPU, hours | [[2026-10-09-two-organisms-in-one-picture]] |
| W2 | our objective trained on ToL-10M, against BioCLIP-1 on the same data | ~2.5 h/epoch | isolates the objective from the data. [[2026-08-28-two-directions-checklists-and-our-objective-on-tol]] |
| O2 | open-set as enrolled taxa grow from 12 K to 204 K, on cached ToL embeddings | 1 GPU | does the scoring-rule result hold across class count? |
| K1+ | regional checklist **plus** abstention | eval only | should recover the tail damage K1 measured |
| — | trap order dataset | owner | owner is transferring it; needed to score W3's order classifier |

Closed backlog rows (RESULTS and the linked entries hold them): TF (tol256-v1 frozen 2026-11-12), W3 (tol-full
done 2026-11-17), TL8 (Z23), CF (negative, [[2026-11-19-does-the-cosine-heads-clamp-floor-cost-accuracy]]), MR (Z22:
no MixRes run for Otto).

## 4. Decided not to do — each closed for a reason

- **More in-distribution accuracy**: saturated; the headroom is under shift.
- **LDAM, background suppression**: classifier adaptation subsumes that family (T2b; on hold, its trunk was not frozen: [[2026-11-05-the-frozen-stages-were-not-frozen]]).
- **Re-tuning the ArcFace margin**: two cheap proxies failed for principled reasons; the margin is worth ~0.8 pt.
- **The autoregressive head**: lost by 20 pt.
- **Uniform sampled softmax, low-rank or proxy-free heads for 1 M species**: all measured dead (H2-H4); a 50-image floor makes the matrix fit instead.
- **Re-litigating staged vs end-to-end**: a tie at 198 M once the noise floor was measured (G3b). The stages were short end-to-end fine-tunes, not frozen (2026-11-05).
- **Higher resolution for ToL runs**: tol256 is stored at 256 px and the owner will not reload larger images (2026-11-21, said twice). The levers are schedule, length, model size, augmentation with more passes, and data.
- **Weight interpolation (WiSE-FT) for v3**: WI1's trunks at alpha 0.25 / 0.5 / 0.75 are worse than both ends, on few-shot species and NeWT alike (closed by the owner 2026-12-05; alpha 0.9 not run): [[2026-12-04-does-weight-interpolation-keep-v2s-accuracy-and-recover-its-generality]].

## 5. Caveats to carry

- **The conv-backbone "frozen" stages trained the whole network** (2026-11-05): L4, T2, F2, the G and R series. The claims built on them are on hold until the mini_trainer reruns: the spine (C2), "cRT removes the trade", the staged recipe. BioCLIP-2's frozen stages held. [[2026-11-05-the-frozen-stages-were-not-frozen]]
- **Noise floors depend on the training regime.** Probe spread is ~0.004 between end-to-end runs and ~0.012 between short fine-tuning stages; identical 198 M staged runs differed by 3.74 pt once (G3b). On the test fold, retraining moves species macro-F1 by ~0.000 and family by ~0.002 (A5, V2). Claim nothing under ~3x the matching floor.
- **Thresholds do not transfer between models or embedding spaces.** Rankings do; abstention, novelty and temperature values must be refitted.
- **The labels mix species.** 163 classes contain images of another species and 281 share a species with another class; 19 of the 486 trap species are affected. Comparisons stand; those species' absolute scores do not. Check any withheld-species set against COL XR before reading it (N2's near-novel stratum was 92 % a duplicate). [[2026-11-03-the-training-labels-inherit-gbif-backbone-errors]]
- **Every lepinet head learned a per-class scale and bias** (fastai trains the "frozen" `g` and bias). No reported number changes; mini_trainer keeps them frozen unless asked. [[2026-08-06-the-cosine-head-is-not-unit-norm]]
- **Score two models on the same classes and the same macro convention.** E3's line 1 counts predicted-only classes at F1 0; a model that cannot name a species loses it from its vocabulary (2026-11-27, 2026-12-01; AGENTS.md section 4).

## 6. How to run things

Cluster rules are in [`ucloud/README.md`](ucloud/README.md). **Scale discipline (owner):** test a new mechanism at
20 M; promote to 198 M once, when the recipe stops moving. Costs: ~1,100 img/s at 20 M, ~480 img/s
at 198 M; a 5-epoch 20 M run is ~6.4 h.

## 7. Sessions today

This layout changes: check `tmux ls` and `cco ls` (account, status and folder of every session). The rules that hold
whatever the layout are in `AGENTS.md` section 5. As of 2026-12-04:

| tmux | role | where | account |
|---|---|---|---|
| `lepinet` | supervisor: commits, writes paper pieces, receives every side-session finding | this repo | `claude` (`~/.claude`) |
| `mt` | runs training in mini_trainer | `~/codes/mini_trainer`, worktree `.worktrees/lepinet-integration`, branch `feature/lepinet-integration` | `claude2` (`~/.claude-ecos`) |
| `nemo` | Nemo work on the main mini_trainer checkout, branch master: never switch its branch | `~/codes/mini_trainer` | `claude2` |
| others (`tol`, numbered) | side sessions in this repo; report to `lepinet` through tmux | this repo | `claude2` |
