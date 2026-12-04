# Labelling the AMI ERDA detections at order level

**Kind:** subproject · **Status:** OPEN (2026-11-30). Pipeline (`dev/124`) and order head (`dev/123`) built
and tested on one B200 with the E18 checkpoint. The full run waits for the final model. Before it, the owner
decides the rule for Other: the test showed the inherited "outside the 16" rule sends small midges to Other.

Owner's request (2026-11-30): one new row per detection in every AMI snapshot parquet on ERDA (AU's research
data store), labelled at order level with ToL v2. Kim Bjerge's 16 categories word for word, plus Other. The
images are downloaded and cropped on a UCloud GPU, with at most 16 downloads at once (ERDA's limit). The output
is a zip of the updated parquets. A cost estimate goes to the owner before the full run.

## The data

- 71 snapshot series, latest version of each (versions are cumulative).
- 12,187,349 detections in 859,631 images, 2022-2025; 2024-2025 hold 10,998,785 in 771,924.
- The images are 4096 x 2160 JPEG, with a median of 0.62 MB (about 0.55 TB in all). They are streamed and
  never stored.
- Each detection is cropped from its full image by the box (x1, x2, y1, y2: the crop's diagonal). One crop was
  checked by eye.

## The order head on E18 (Kim's data, macro F1 over his 16)

Recipe v1 (dev/120, on tol_full) was refit on E18. Folds as in dev/115: "kim" is his own split; LV, OH and SS
are each site held out, fit on the other two.

| fold | raw ToL, E18 (v1) | head (a), E18 (v1) | combination, E18 |
|---|---|---|---|
| kim | 0.825 (0.826) | 0.959 (0.961) | 0.938 |
| LV | 0.834 (0.810) | 0.856 (0.885) | 0.876 |
| OH | 0.731 (0.730) | 0.853 (0.863) | 0.826 |
| SS | 0.799 (0.812) | 0.867 (0.872) | 0.871 |

- Raw ToL matches v1. Head (a) is 0.2 to 2.9 points lower, on a checkpoint 18 epochs into 30.
- The regularisation C was 0.1, the lowest value of dev/115's grid, in all four folds. For the final refit,
  widen the grid downward.

## The order head on the final weights (lepinet-ami-full, 2026-12-01)

Same recipe and folds; C chosen on 10 % of each training part from 0.01 to 100 (picked 0.03, 0.03, 0.01, 0.01; the
scores across the grid differ by at most 1.2 points, so the lower edge costs little).

| fold | raw ToL: final (E18, v1) | head (a): final (E18, v1) | combination: final (E18) |
|---|---|---|---|
| kim | 0.850 (0.825, 0.826) | 0.962 (0.959, 0.961) | 0.932 (0.938) |
| LV | 0.853 (0.834, 0.810) | 0.861 (0.856, 0.885) | 0.885 (0.876) |
| OH | 0.753 (0.731, 0.730) | 0.850 (0.853, 0.863) | 0.807 (0.826) |
| SS | 0.838 (0.799, 0.812) | 0.883 (0.867, 0.872) | 0.905 (0.871) |

- Means over the three held-out sites (LV, OH, SS): raw ToL 0.815 (E18 0.788, v1 0.784); head (a) 0.865 (E18 0.859,
  v1 0.873); combination 0.865 (E18 0.858).
- So the final weights lift ToL's own order reading by 3.1 points over v1, while the linear head on its trunk features
  stays 0.9 below v1's (LV -2.4, OH -1.3, SS +1.1).
- The "outside the 16" rule sends 0.13-0.62 % of Kim's crops to Other per fold (E18: 0.3-1.8 %).

## Throughput (one B200, 48 vCPU, 16 download slots)

`progress.jsonl` per run. Rates are counts divided by wall-clock seconds; gpu_busy is the time in the model
forward divided by wall-clock time.

| run | snapshot | crops per image | images/s | crops/s | MB/s | gpu_busy |
|---|---|---|---|---|---|---|
| t1, 40 workers, batch 512 | avjf_denmark_2025 | 10.8 | 63.5 | 683 | 63 | 0.33 |
| t2, 44 workers, batch 1024 | abms_sweden_2025 | 14.8 | 62.8 | 932 | 155 | 0.44 |
| t3, 24 workers, batch 512 | mambo_cirad_2025 | 49.5 | 33.6 | 1,661 | 33 | 0.81 |

- With few crops per image, the rate is set by the downloads: about 65 images/s whatever the image size (0.9 MB
  in t1, 2.4 MB in t2). That is about 0.25 s per request per slot, so the limit is latency, not bandwidth.
- With many crops per image, the GPU sets it: about 1,700 crops/s at 83 % busy.
- No download failed (0 of 42,461 images).

**Full-run estimate.** For each file, time = images / 65 and crops / 1,700. The two stages overlap, so per file
the time lies between their maximum and their sum.
- All years: 3.7 h to 5.7 h.
- 2024-2025 only: 3.3 h to 5.1 h.
- Embedding Kim's crops and refitting the head adds 11 min.
- Plan an 8 h cap. Parts are resumable.

## Other: two findings

**1. The "outside the 16" rule sends small midges to Other.**
- The rule (v1): Other when ToL puts more than half its mass outside Kim's 16 categories.
- In mambo_cirad_2025 it sends 20.7 % of crops to Other.
- 68,004 of them (11.0 % of the file) are read by ToL as Odonata (dragonflies). The combined 16-class answer for
  those crops is Diptera Nematocera in 88 % of cases.
- A sheet of 42 shows slender, long-legged midges, no dragonflies.
- In the Danish and Swedish files the Odonata share is 0.2 % and 0.7 %.
- ToL's other outside groups there are mostly protists or vertebrate names on blobs and dirt, where Other is
  right, plus springtails, thrips and psocids, real arthropods outside the 16.
- On Kim's labelled crops every outside call is an error, because all his crops are in the 16. The rule makes
  0.3 % to 1.8 % such errors per fold.
- Raising the 0.5 threshold does not help: the median inside mass of the misread midges is 0.25.

**2. A cut on nearest-species cosine is not gentle on trap crops.**
- max_cos is the cosine between the crop's embedding and the nearest of the 190,199 species rows.
- The cut was set at a low percentile of Kim's specimens (Vegetation excluded):

  | percentile | cut |
  |---|---|
  | 0.1 % | 0.284 |
  | 0.2 % | 0.299 |
  | 0.5 % | 0.321 |
  | 1 % | 0.340 |

- Set from the other two sites, the 0.2 % cut removes 0.07 / 0.13 / 1.00 % of the held-out site's specimens (LV,
  OH, SS).
- On the ERDA test crops it removes 3.4 / 0.8 / 3.1 % (t1, t2, t3).
- Sheets of crops not already Other:
  - below 0.299: about a quarter are small but recognisable insects, including a blurred moth like the owner's
    examples 1 and 10. 5 are egg batches, and the rest are blobs and fragments;
  - between 0.299 and 0.321: mostly real midges and small flies, plus 7 egg batches.
- The cosine to the nearest species falls with crop size, because a 40-pixel midge cannot be matched to a
  species. So it measures "identifiable to species", not "is a specimen". That is the wrong grain for an order
  label.

**Egg batches.** Kim's scheme has no class for them. ToL's top names are slime moulds and Mnesampela privata, a
moth known for its egg batches. The order head calls them Lepidoptera Macros.

## Changes made

- The GPU pass now stores both experts' 16-class probabilities per crop (`p_order_head_16`, `tol_mass_16`, float16).
  Any rule for Other can then be applied in `merge` (CPU, minutes) without a second GPU pass.
- `dev/123 build` saves head (a)'s out-of-fold probabilities (`oof_kim`, `oof_site`). They serve the calibration
  table (score bin to share correct) and the tuning of any rule.

## Proposal (awaiting the owner)

- **Product of experts over 17 classes.**
  - Head (a) was never trained on Other, so it gives Other a small fixed probability κ.
  - ToL gives Other its mass outside the 16.
  - A crop is Other only when ToL is confident outside *and* head (a) is not confident in a category.
- **Choosing κ.** Pick κ so that at most 0.2 % of Kim's specimens go to Other, with each site held out. Then check
  it on sheet D's midges (they should leave Other) and on the mothbot crops the owner reviewed (snails and dirt
  should stay Other).
- max_cos stays a column with its percentile table and decides nothing. Blur stays a column too (owner, 2026-11-30).

## The 17-class rule on the final run (2026-12-01)

For a crop, m_c is ToL's mass on Kim's category c, m_out ToL's mass outside the 16, and p_c head (a)'s probability.
P(c) is proportional to p_c x m_c and P(Other) to kappa x m_out. So Other wins when
s = log(m_out) - log(max_c p_c x m_c) exceeds t = -log(kappa). t is the 99.8th percentile of s on Kim's crops, with
head (a) out of fold and each site held out. Every Kim crop belongs to the 16, so each crop sent to Other there is
an error. Script: the supervisor's scratch `kappa.py`; the rule goes into `dev/124 merge` once the owner has reviewed it.

| q (share of Kim's crops sent to Other) | t | kappa | per site LV / OH / SS | cut from the other two sites |
|---|---|---|---|---|
| 0.1 % | 4.33 | 0.013 | 0.06 / 0.05 / 0.20 % | 0.03 / 0.04 / 0.41 % |
| **0.2 %** | **3.76** | **0.023** | 0.11 / 0.08 / 0.41 % | 0.07 / 0.07 / 0.85 % |
| 0.5 % | 3.02 | 0.049 | 0.29 / 0.15 / 1.05 % | 0.20 / 0.14 / 2.21 % |

- At 0.2 %, 136 of the 251 Kim crops sent to Other are his Ephemeroptera, mostly at SS: ToL puts their mass outside
  the 16. The v1 rule (m_out > 0.5) sends 0.30 % of his crops to Other.
- On the 9.69 M ERDA crops of the full run (retry not included): Other 4.48 % by the v1 rule, 4.06 % by kappa;
  2.03 % leave Other and 1.61 % join it.
- The midges ToL misreads as Odonata are far fewer on the final weights: 2.1 % of mambo_cirad_2025 against 11.0 % on
  E18. Kappa takes 44 % of them out of Other there, 88 % into Diptera Nematocera.
- Egg-batch references: the 10 clean egg batches of the test sheets (A 6, 16, 21, 22, 33; B 1, 5, 13, 29, 39; B 12 and
  41 mixed), embedded with the final release (`egg_refs.npz`). Pairwise cosine 0.52 to 0.78. All 12 come from
  avjf_denmark_2025, probably a few physical batches photographed over several nights.

## Owner's answers (2026-12-01)

- **Egg batches go to Other.** Neither model has a class for them, so they need a reference in the embedding: the
  egg-batch crops from the review sheets as examples, cosine to them, and a threshold the owner reviews on sheets.
- **The 17-class combination is agreed in principle.** The owner reviews the cut-off on image sheets ("put me in
  the loop").
- **Small crops: keep looking, cheapest first.** Midges are not the focus. The ladder:
  1. no training: calibrate the cosine score within crop-size bins (size-conditional conformal), so a small crop is
     compared with Kim's small crops;
  2. no training: score against Kim's labelled crops (nearest neighbour) instead of ToL's species rows;
  3. a head with an explicit Other class, from owner-labelled examples (egg batches, dirt, snails);
  4. the species head retrained on the frozen trunk with down-scaling augmentation;
  5. the trunk fine-tuned with mixed resolutions.

  Z24 rejected resolution augmentation for moth classification at 124-178 px. That says nothing about 40-pixel
  crops or about the open-set score, so a CPU check at 32-64 px comes before any training.

## Log

- 2026-11-30: test job lepinet-ami-test (12486022) done. Outputs in `/data/au761367/benchmarks/ami_erda_out_test`,
  sheets in its `openset_review/`. Vectors and out-of-fold probabilities added; CPU smoke test of run and merge
  passed.
- 2026-12-01: owner's GO for the full run (2024-2025 only; crop embeddings kept on UCloud, about 25 GB; each merged
  snapshot written under its next version number; the owner is told before any upload to ERDA). Final release exported
  from tol_bundle_sp's last.pt (verification PASSED; trunk sha256 70feb807...). lepinet-ami-full submitted 18:22
  (12487970): Kim's crops embedded, the order head refitted with C down to 0.01, then every 2024-2025 detection.
- 2026-12-01: lepinet-ami-full DONE (exit 0). Kim's crops 141 s, order head 597 s, GPU pass 13,135 s (3.65 h,
  inside the 3.3-5.1 h estimate): 771,924 images, 58.8 images/s, 738 crops/s, gpu_busy 0.35. **1,310,912 of the
  10,998,785 crops (11.9 %) failed, all HTTP 404**, in 11 of the 50 snapshot series: avjf_denmark_2024 and ten
  ias_*_2024 (eight entirely), plus one crop in abms_finland_2024. Cause: the snapshots point at four source shares,
  and under two of them (avjf 2024, ias 2024; 101,478 images) the path starts at the year (`2024/denmark/...`) where
  the others start at the project (`avjf/...`); swapping in the share the owner gave keeps the path, which does not
  exist there. Both the source URL and the owner's share with the project folder in front return 200. The test
  (lepinet-ami-test) missed it because its three snapshots were all 2025. Fixed in `share_url` (project folder put in
  front when the path starts with a year), checked on 2 failed images in each of the 11 snapshots (200), the
  abms_finland image still 404 (a missing file). Progress logging stalled during each failing stretch, because only
  successful crops reach the batcher; the failures showed only as jumps in `fail`. Retry submitted 22:28
  (lepinet-ami-retry 12488193): the 11 snapshots rerun whole into out_retry; out_full untouched.
- 2026-12-01: lepinet-ami-retry DONE (exit 0; GPU pass 1,868 s, 109,995 images, 59 images/s). Every crop of the 11
  snapshots labelled except **4,781 crops in 344 images of ias_france_2024's deployment FR2**: all of FR2 returns 404 on
  the original source link too, so those files are missing from ERDA, not misaddressed. With the retry in place of the 11
  snapshots: **10,994,003 of 10,998,785 crops labelled (99.96 %)**; 4,782 left as `download: http 404` (FR2 plus the
  abms_finland image). Parts in `/data/au761367/benchmarks/ami_erda_out_full/parts_retry` (no embeddings).
- 2026-12-02: the 17-class rule rerun on all 10,994,003 crops (cut unchanged, t = 3.758): Other by the v1 rule 4.32 %,
  by kappa 3.94 %; 1.95 % leave Other, 1.56 % join it (on the 9.69 M crops before the retry: 4.48 / 4.06 / 2.03 /
  1.61 %). Four review sheets of 42 crops each (K1 leave Other, K2 join Other, K3 just above the cut, K4 just below; at
  most 3 per snapshot series) in `/data/au761367/benchmarks/ami_erda_out_full/kappa_review/`, sent to the owner.
- 2026-12-02: egg batches. Crop embeddings downloaded (415 files, 21 GB, `/data/au761367/benchmarks/ami_erda_out_full/emb`;
  the 11 retried snapshots from out_retry). A first pass read the full run's files for those 11 (NaN rows where crops
  had failed) because the snapshot list ended each name in `/`; an assertion on NaN rows stopped it, and the files were
  replaced (only FR2's 4,781 failed crops are NaN now). Each crop's max cosine to the 10 clean references
  (`egg_cos.parquet`): median 0.08, 99.9th percentile 0.54. At or above 0.70: 4,075 crops (0.037 %), 4,057 of them in
  avjf_denmark_2025, the references' own snapshot (the same few batches on many nights); 0.60-0.70: 2,329 (1,456 in
  avjf_denmark_2025); 0.50-0.60: 10,955; 0.40-0.50: 46,193. Sheets (`egg_review/`, at most max(3, ceil(42 / snapshots))
  per snapshot): at or above 0.70, 22 of 25 are egg batches; 0.60-0.70, 4 of 42, all from avjf_denmark_2025, the rest
  debris, wing fragments and a few small insects; 0.50-0.60, no clear egg batch, mostly debris and timestamp overlays.
  Kappa calls the egg batches Other, Lepidoptera Macros or Vegetation. Sent to the owner with a proposed cut of 0.70.
- 2026-12-02, owner's answers: **egg batches to Other at cosine 0.70 or above** ("Yes"); **the 4,782 crops missing from
  ERDA are given up**; kappa sheets labelled crop by crop (insect, or dirt, blur, screw). Scored
  (`kappa_review/owner_labels.csv`), share the owner calls Other:

  | sheet | what it holds | Other (owner) | kappa right |
  |---|---|---|---|
  | K1 | v1 rule Other, kappa a category | 17 / 42 (40 %) | 25 / 42 |
  | K2 | v1 rule a category, kappa Other | 19 / 42 (45 %) | 19 / 42 |
  | K3 | Other by kappa, just above the cut | 23 / 42 (55 %) | 23 / 42 |
  | K4 | a category by kappa, just below the cut | 9 / 42 (21 %) | 33 / 42 |

  - Net, kappa against the v1 rule, weighting each sheet by the share of crops it stands for (1.95 % leave Other, 1.56 %
    join): right moves 0.60 x 1.95 + 0.45 x 1.56 = 1.87 % of crops, wrong moves 0.40 x 1.95 + 0.55 x 1.56 = 1.64 %; net
    +0.23 points, standard error 0.38 (binomial, n = 42 per sheet). **The two rules are level on insect against Other.**
  - At the cut, 55 % of the crops just above are Other and 21 % of those just below: the cut sits near the point where
    calling a crop Other is right half the time, so it is near the best cut for equal costs.
  - On the 168 labelled crops, no stored signal separates insect from Other well (AUC for Other, 0.5 = chance): ToL's
    max cosine 0.67, edge sharpness 0.63, Laplacian sharpness 0.60, s 0.60, cosine to the nearest Kim crop 0.59, crop
    side 0.56. A sample drawn from the hard zone understates separation over all crops, but it says rungs 1 and 2 of
    the small-crop ladder alone will not fix this boundary.
  - The owner tolerates errors on very small crops. Rule kept for the merge: kappa and egg batches at 0.70 (no blur
    rule: none was set on the final order head, so the full run applied none, and the review covered kappa alone).
- 2026-12-02: **Kim's mcc24 against ours on the 10,994,003 labelled crops** (ours = kappa + egg at 0.70;
  `kim_vs_ours_crosstab.csv`): exact agreement over 16 + Other 65.1 %. Lepidoptera (Macros or Micros): both 1,798,461;
  ours only 796,736 (Kim: Trichoptera 229,738, Hemiptera 161,110, Diptera Brachycera 96,349, Nematocera 84,222,
  Ephemeroptera 79,191, Araneae 62,208); Kim only 138,026 (ours: Vegetation 44,242, Trichoptera 27,027, Other 24,414);
  neither 8,260,780. Lepidoptera in total: Kim 1,936,487 (17.6 %), ours 2,595,197 (23.6 %). Where both say Lepidoptera,
  Macro / Micro agree on 92 %. Simple random samples of 42 from each disagreement (`lep_review/`) sent to the owner. By
  eye: Kim-only holds snails, slugs, dirt and timestamp overlays (ours right) and some moth-like insects we call
  Trichoptera; ours-only is mostly small moth-like insects Kim calls Trichoptera, Hemiptera or Ephemeroptera, the
  caddisfly / micro-moth boundary, which needs the owner's eye.
- 2026-12-02: BT7 redone with v2 and the agreed rule (scratch script, `dev/123`'s Model and `dev/120`'s zip writer):
  running on CPU, output `/home/au761367/Documents/mothbot/AMI_IAS_tolv2.zip`.
- 2026-12-02, owner on the Lepidoptera sheets: L1 (ours Lepidoptera, Kim not) 13 of 42 clearly not Lepidoptera (#1, 2,
  5, 6, 7, 10, 11, 12, 16, 18, 24, 25, 35); L2 (Kim Lepidoptera, ours not) 2 of 42 probably Lepidoptera (#38, 39).
  Scaled to the cells (share times count; SE = sqrt(p(1 - p)/42)): about 550 k of our 797 k extra crops are moths
  (an upper bound: the 29 not flagged include uncertain ones), 247 k are not; 131 k of Kim's 138 k are not moths.
  Taking the crops both call Lepidoptera as right, Lepidoptera recall is 0.997 for ours and 0.766 for Kim's, precision
  0.905 and 0.932 (RESULTS BT9). Owner's other decisions: hold the ERDA upload until ToL's back-off and species rows are
  in; mt's local commits pushed (tip 2283a75, the spread order of bsp4-run now on GitHub).
- 2026-12-02: BT7 redone with v2 (RESULTS BT8): on the 2,470 crops ToL reads as box tree moth, Kim's classifier says
  Lepidoptera on 53.3 %, ours on 100 %.
- 2026-12-02: ToL back-off rows: no per-image outputs of the final model exist for tol256 val or test (mt). mt prepares
  one pass over both folds (3.05 M images each; fp16 embeddings, per-rank top 5, labels at 7 ranks; about 1.5 B200-h),
  submitted if budget_check passes without owner approval.
- 2026-12-02, owner agreed: the second ERDA pass for the joined order head (lepinet-ami-raw 12489116: every 2024-2025
  detection again with the untrained ViT-L/16's features kept beside each part; 57.5 images/s, GPU 72 % busy, so still
  download-bound, about 3.7 h); three rows per detection (`lepinet-tolv2` order and species, `lepinet-tolv2-confident`
  at the back-off rank, no row when no rank is confident); ToL's answered taxa matched to the GBIF backbone (names with
  authorship, usage keys; the box tree moth comes back as *Cryptographis perspectalis* Walker, 1859, key 1886179,
  accepted in today's backbone). `dev/124 merge` rewritten for this; crops the second pass misses fall back to v2's own
  head with its own cut. Version names follow the series' convention v<YY>.<MM>.<counter>: December's next version of
  snapshot_x_v26.11.4 is v26.12.5. ERDA checked today: none of our 50 series has a newer version; three new 2024-2025
  series are empty (header only).

- 2026-12-02: second pass done (lepinet-ami-raw 12489116, 17,190 s, about 4.8 B200-h, 44.9 images/s, GPU 70 % busy):
  10,994,003 crops with the untrained ViT-L/16's features, the same 4,782 failures as the full run (the files missing on
  ERDA). Downloaded (22.5 GB, 415 chunks).
- 2026-12-02: the first full merge reached 13 GB of memory on abms_sweden_2024 (2.3 M rows) and was stopped before
  avjf_denmark_2025 (33.2 M rows, 4.1 M detections). Two causes: each snapshot was read whole and its base rows copied
  three times in pandas; and the order head ran on a whole chunk at once, up to 386 k crops (a 3.2 GB float32 matrix
  plus copies). `dev/124 merge` now streams the snapshot (rows copied batch by batch, then a second pass over the mcc24
  rows builds the new rows in Arrow) and runs the head in slices of 50 k crops on memory-mapped features. Checked: the
  streamed writer equals the original merge row for row on abms_bulgaria_2024 and abms_sweden_2024 (schema with
  metadata, original rows, new rows, side tables); the sliced head against the 19 snapshots the stopped run finished:
  labels, names, GBIF ids and row counts identical, only BLAS rounding differs (scores within 2e-6, side-table values
  within 6.2e-6). Full merge: 7 min 43 s, 5.0 GB peak, 4 cores.
- 2026-12-02: merged (`/data/au761367/benchmarks/ami_erda_merge_final`, zip 3.2 GB, 50 snapshots + 50 side tables +
  README): 10,994,003 detections labelled, all with the joined head (no fallback needed); Other 319,488 (2.91 %), of
  which egg batches 4,075 (4,057 in avjf_denmark_2025); confident rows 9,831,524 (89.4 %; 10.6 % have no confident
  rank, as in the back-off entry); 31,819,530 new rows = 2 x labelled + confident; species with a GBIF key 99.87 % of
  detections. Every snapshot keeps the source schema exactly and has its source rows plus ours. Names as in
  `version_names.csv`; ERDA re-checked 18:20: no newer version of our 50 series, none of the new names exists yet.
  Upload waits for the owner.
- 2026-12-02, incident: the supervisor session was killed twice by systemd-oomd while checking the merge. The check
  script read two whole 21 M-row snapshots into pandas (abms_sweden_2025), the same pattern just removed from the
  merge, and ran inside the session's tmux scope, so oomd took the session with it. Fix: the check reads only our
  rows, six columns; and a PreToolUse hook (`.claude/hooks/memcap.py`, CLAUDE.md section 3) now runs every agent
  command under a 16 GiB address-space cap, so an oversized allocation fails at once instead of building pressure
  (tested: the largest merge and torch imports run under it; a 30 GB allocation raises MemoryError).
- 2026-12-03, owner: every detection gains three rows, and the per-taxon thresholds go into the extra files. The third
  row (`lepinet-tolv2-confident`) is now the back-off answer with abovethreshold true, or, for the 1,162,479 detections
  (10.6 %) confident at no rank, ToL's top kingdom and its probability with abovethreshold false (below that kingdom's
  threshold by construction). This follows the snapshots' own convention: mcc24, nemo and the BioCLIP-2 rows also have
  a row for every detection and mark the confident ones with abovethreshold. Default kingdoms: Animalia 974,618,
  Plantae 117,980, Fungi 49,240, Chromista 10,902, Protozoa 9,710, Bacteria 23, Viruses 6; the four not yet in the
  GBIF table were matched (keys 3, 4, 7, 8). `dev/126 apply` now keeps each crop's top kingdom (rows otherwise
  identical on all 50 files); `dev/126 thresholds` writes `tol_thresholds.parquet` (237,563 taxa: threshold, own or
  pooled, validation counts, lineage, GBIF name where matched), recalibrated from the validation rows and asserted
  equal to `theta.npz`. Merge re-run: 4 min 42 s, 5.1 GB peak; 32,982,009 new rows = 3 x detections. Checked against
  the first merge on all 50 snapshots (our rows only, filtered reads, 3.4 GB peak): order and species rows identical,
  confident rows identical apart from abovethreshold, one third row per detection, row counts and schemas right. Zip
  3.3 GB, `/data/au761367/benchmarks/ami_erda_merge_3rows/ami_detections_tolv2.zip` (supersedes `ami_erda_merge_final`).
- 2026-12-03, owner: "yes upload to erda all of that". ERDA re-checked first: all 50 current versions present, no newer
  version of any of our series, none of the new names taken. Uploaded with one sftp session (no concurrency), each
  snapshot written as `<name>.uploading` and renamed once complete, so no half-written file ever carried a snapshot
  name: the 50 snapshots into `/ecos-snapshot/data/ami/detections/` (now 379 snapshot files), the 50 side tables,
  README.txt and tol_thresholds.parquet into a new folder beside it, `/ecos-snapshot/data/ami/lepinet_tolv2_extras/`.
  34 s for 3.3 GB. Checked: every file present with its local size, no `.uploading` left. The folders' `index.html` and
  `index.json` (someone else's generator, last run 2025-10-28 and 2025-11-10) were not touched, so they do not list
  the new files. Status: done; the zip stays local.
