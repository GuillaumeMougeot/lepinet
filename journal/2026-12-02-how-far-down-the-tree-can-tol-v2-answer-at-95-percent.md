# How far down the tree can ToL v2 answer at 95 % precision?

**Kind:** research · **Status:** RESOLVED (2026-12-02): on tol256 test, 75.0 % of images answered at species and 95.2 % correct where
answered; on Flemming's trap crops 64 % at species, 85 % correct there, 88 % overall. Per-taxon thresholds answer
4.6 points fewer at species than one per rank. Predictions written before the probabilities were computed.

## The question

The owner (2026-12-02), for the 11 M AMI crops: "Calibrate the backoff policy for each taxon on ToL validation set.
Evaluate it on the test fold. Add three lines in the AMI trap predictions for the ToL model: order (Kim's categories
+ Other); the true confident prediction of ToL at the level it has backed off; species." The ERDA upload waits for
these rows (owner, 2026-12-02).

## Method (`dev/126`)

- **Probabilities.** One species softmax summed up the taxonomy (genus probability = sum of its species), from the
  stored L2-normalised 1024-d embedding: the release's own scoring, float32 with TF32 off, the same code for
  validation, test and AMI (lepinet-tol-backoff). mt's dump of tol256 val and test (3.05 M images each, labels at 7
  ranks) supplies the embeddings.
- **Policy.** From species up to kingdom, answer at the first rank where the top taxon's probability reaches that
  taxon's threshold.
- **Calibration, per taxon, on val.** A taxon that is the top answer of at least 30 validation images at a rank gets
  its own threshold: the lowest at which those images are at least 95 % correct. Rarer taxa share their rank's pooled
  threshold. Rank by rank: each rank is calibrated on the validation images not already answered at a finer rank,
  because those are the images it will see. (A first version calibrated every rank on all images; on a 2,048-image
  smoke test its genus answers were 84 % correct, not 95 %, because the images reaching genus are the hard ones.)
- **Control.** The same with one threshold per rank, no per-taxon thresholds.
- **Score, on test.** Share answered at each rank, precision at each rank, mean depth; plain top-1 at each rank as the
  reference.

## Predictions

- Precision on test within 94-96 % at every rank (val and test are drawn from the same distribution).
- About three quarters of test images answered at species (the smoke test: 78 %; species top-1 is about 85 %).
- Per-taxon thresholds answer more images at species than the per-rank control at the same precision, by 2-5 points:
  a reliable taxon needs a low threshold, a confusable one a high one, and one threshold per rank must suit the worst.
- On trap crops (Flemming's, labelled), precision falls below 95 %, to 80-90 % at species, because the thresholds are
  calibrated in distribution and trap images are not. That is what the AMI rows will carry, and it should be said in
  their README.

## Results (2026-12-02)

lepinet-tol-backoff 12489185 (the second attempt; the first found no `predict.py` in the staged release): val 73 s,
test 70 s, the AMI crops 241 s on one B200. Calibrated on val (3,050,136 images, target 95 %, 30 answers for a taxon's
own threshold): 30,762 species, 4,450 genera, 1,045 families ... have their own threshold; 183 species are never
confident enough at species.

**Test fold** (3,045,752 images):

| answered at | per taxon: share | correct | per rank only: share | correct |
|---|---|---|---|---|
| species | 74.95 % | 95.16 % | 79.53 % | 94.98 % |
| genus | 15.51 % | 95.35 % | 11.52 % | 94.99 % |
| family | 4.23 % | 95.59 % | 3.63 % | 94.99 % |
| order | 1.61 % | 95.78 % | 1.54 % | 95.19 % |
| class | 2.32 % | 95.24 % | 2.45 % | 95.01 % |
| phylum | 0.43 % | 96.01 % | 0.48 % | 95.16 % |
| kingdom | 0.45 % | 95.59 % | 0.32 % | 95.55 % |
| none | 0.51 % | | 0.52 % | |
| **where answered** | **99.49 %** | **95.23 %** | 99.48 % | 94.99 % |

Plain top-1, for reference: species 0.851, genus 0.934, family 0.962, order 0.975, class 0.989.

- **Precision 94-96 % at every rank: right** (95.2-96.0 per taxon, 95.0-95.6 per rank).
- **About three quarters at species: right** (75.0 %).
- **Per-taxon answers more at species than per-rank: wrong, the other way.** It answers 4.6 points fewer at species
  (75.0 against 79.5 %). One threshold per rank only holds the rank's average at 95 %, so easy species run above it and
  carry confusable ones below; per-taxon thresholds hold each species near 95 %, which costs coverage.
- **What per-taxon buys is small.** Over the species with at least 20 test answers, precision p10 0.892 against 0.882;
  answers in species under 80 % precision 0.9 % against 1.4 %, under 90 % 10.6 % against 10.3 %. With 30 to a few
  hundred validation answers per species, a per-species threshold is noisy (val 96.0 % at species fell to 95.2 % on
  test, against 95.0 to 95.0 for per rank), and 20-answer test precisions are noisy too (binomial SE about 0.05).
  Per taxon is what the owner asked for and it is used for the AMI rows; per rank would answer 4.6 points more crops
  at species at 95 % on average.

**AMI crops** (10,994,003, per taxon): species 17.9 %, genus 5.4 %, family 22.9 %, order 8.0 %, class 8.3 %, phylum
0.2 %, kingdom 26.8 %, none 10.6 %; 32,562 distinct taxa answered (species row and back-off row together). Trap crops
back off far more than tol256's test images, as expected: many are small, blurred, or not organisms. Their precision
cannot be measured without labels; mt scores the same policy on Flemming's labelled trap crops (the fourth prediction).

**Trap crops, Flemming's dataset** (mt, same code and thresholds, r0 view, all 47,905 crops; truth taken up ToL's
taxonomy; 585 crops whose species ToL cannot name are scored at their finest true rank; `plans/bundle/flem-backoff.csv`):

| | answered | correct where answered | at species: share / correct | genus | family | order |
|---|---|---|---|---|---|---|
| whole set | 99.74 % | 0.879 | 63.96 % / 0.850 | 7.99 % / 0.851 | 20.09 % / 0.941 | 4.14 % / 0.997 |
| probe-HO | 99.84 % | 0.893 | 55.15 % / 0.864 | 7.94 % / 0.646 | 29.33 % / 0.988 | 3.99 % / 1.000 |

- **Prediction 4 (80-90 % at species on traps): right**, 0.850 (0.864 on probe-HO), against 0.952 on tol256 test.
- Plain species top-1 on the same view is 0.679: the policy buys 17 points of precision by backing 36 % of crops off.
- 3.5 % of crops go straight to kingdom: Lepidoptera, Insecta and Arthropoda have their own thresholds (0.70, 0.81,
  0.88), set on the hard validation images that reach those ranks, and trap moths fall below them while Animalia
  (0.74) passes.
- This is the figure the AMI rows carry: about 85 % at species, 88 % overall, on trap crops of moths and their
  neighbours; on non-moth trap crops it is unmeasured.

## Follow-up (owner, 2026-12-03): coverage and macro-F1 at 95 % against 99 %

The owner: "We need to also measure the coverage, and compare both coverage and macro-F1 with 99 % back-off, both on
ToL test fold and Flemming's dataset."

**Definitions.** The policy answers each image at one rank, or none.
- **Implied answer at rank R.** An answer at rank r <= R implies an answer at every coarser rank R: the ancestor of
  the answered taxon at R (the tree's parents, not ToL's separate top-1 at R). An answer coarser than R, or none, is
  no answer at R.
- **Coverage at R:** the share of images with an answer at R, i.e. answered at R or finer. At species it is the
  species answer rate; at kingdom, the rate of answering at all.
- **Precision at R:** the share of those implied answers that equal the true taxon at R.
- **Macro-F1 at R (labelled):** the mean over taxa c with at least one true image at R of
  F1_c = 2 TP_c / (2 TP_c + FP_c + FN_c).
  - An image of c with no answer at R counts as FN_c (missed), not as FP of anything.
  - So abstaining lowers recall, never precision.
  - The reference is plain top-1 at R: no back-off, coverage 100 %.
- **Flemming's crops.** The truth is taken up ToL's tree as mt's `eval/tol/flem_backoff.py` does. A crop whose species
  ToL cannot name enters rank R's scores only where its truth is known at R.

**Prediction (written 2026-12-03, before the 99 % thresholds were computed).**
- **ToL test fold:**
  - 99 %: coverage at species 50-62 % (95 %: 75.0 %), at any rank 93-98 % (99.5 %); precision at species 98.5-99.3 %.
  - Species macro-F1: 95 % is 5-12 points under plain top-1; 99 % is a further 8-15 under 95 %.
- **Flemming:**
  - 99 %: coverage at species 35-50 % (95 %: 64 %); precision at species 0.92-0.96 (95 %: 0.850). Precision stays below
    the target, as at 95 %, because the thresholds come from tol256 photos.
  - Species macro-F1: 99 % under 95 %.
- **Coarser ranks:** at genus and family the 99 % policy loses less, because images backed off from species land there.

**Results (2026-12-03, `dev/126 coverage`, CPU, `/data/au761367/benchmarks/tol_backoff/coverage_95_99.csv`).**
- **Calibration at 99 %** (`theta99.npz`): the same rule, target 0.99.
- **Reproduction check:** the 95 % policy on Flemming reproduces mt's numbers (answered 99.74 %, lenient precision 0.879). At 99 %: answered 83.67 %, 0.963.

Coverage / precision / macro-F1 at each rank, in %:

| data | rank | coverage 95 % | 99 % | precision 95 % | 99 % | plain | macro-F1 95 % | 99 % | plain |
|---|---|---|---|---|---|---|---|---|---|
| tol256 test | species | 74.9 | 51.0 | 95.2 | 98.0 | 85.1 | 68.5 | 41.2 | 77.2 |
| | genus | 90.5 | 73.7 | 97.6 | 99.1 | 93.4 | 83.3 | 65.1 | 87.3 |
| | family | 94.7 | 81.7 | 98.6 | 99.5 | 96.2 | 83.5 | 68.9 | 86.4 |
| | order | 96.3 | 83.6 | 99.0 | 99.6 | 97.4 | 82.9 | 69.8 | 85.9 |
| | any rank | 99.5 | 96.0 | 99.6 | 99.8 | | | | |
| Flemming, all | species | 64.2 | 36.7 | 84.8 | 93.9 | 67.9 | 57.0 | 37.7 | 68.6 |
| | genus | 71.8 | 45.8 | 91.5 | 97.1 | 76.7 | 72.1 | 52.2 | 75.0 |
| | family | 92.0 | 70.7 | 97.3 | 99.0 | 93.8 | 81.8 | 75.0 | 78.3 |
| | order | 96.2 | 70.7 | 99.9 | 100.0 | 99.7 | 98.0 | 82.8 | 99.9 |
| | any rank | 99.7 | 83.7 | | | | | | |
| Flemming, probe-HO | species | 54.7 | 23.8 | 86.1 | 89.8 | 58.4 | 60.1 | 38.8 | 73.8 |
| | family | 92.4 | 62.7 | 98.4 | 99.2 | 95.0 | 74.7 | 66.4 | 75.4 |

Note: "plain" is ToL's top-1 at each rank, with coverage 100 %.

Scoring the predictions:
- **tol256, 99 %, species coverage 50-62 %:** right, at the low edge (51.0).
- **Any-rank coverage 93-98 %:** right (96.0).
- **Precision at species 98.5-99.3 %:** wrong, 98.0. Thirty validation answers cannot pin a 99 % threshold per taxon; validation reaches 99.0 by construction.
- **Species macro-F1, 95 % 5-12 under plain:** right (-8.7).
- **99 % a further 8-15 under 95 %:** wrong, -27.3. Halving the species answers halves recall for most species.
- **Flemming, 99 %, species coverage 35-50 %:** right (36.7).
- **Precision 0.92-0.96:** right (0.939).
- **Macro-F1 under 95 %:** right.
- **Coarser ranks lose less:** right. On tol256 family loses 14.6 against species' 27.3; on Flemming 6.8 against 19.3.

What it means:
- **99 % is expensive.** On ToL's photos it buys 2.8 points of species precision for 24 points of species coverage. On traps it buys 9 points for 28 points of coverage, and 16 % of crops get no answer at any rank (0.3 % at 95 %). The no-answer share comes from the high-rank thresholds at 99 %: Flemming's order coverage equals its family coverage, so no crop is answered at order alone.
- **At family on traps, the 95 % back-off beats always answering** (macro-F1 81.8 against plain 78.3), because abstaining removes the false positives that a wrong family answer spreads over other families. On ToL's photos, plain top-1 is above the back-off at every rank: there, top-1 is accurate enough that abstaining loses more recall than it saves precision.
- **95 % stays the default for the AMI rows.**

## Log

- 2026-12-02: opened; `dev/126` smoke-tested (float32 top-1 equals mt's TF32 values on 99.95 % of 2,048 rows, the
  rest at all coarser ranks; calibration rank by rank reaches 95 % on its own rows). lepinet-tol-backoff waits for mt's
  test fold.
- 2026-12-02: val and test scored (predictions 1 and 2 right, 3 wrong); applied to the AMI crops; GBIF matching of
  the 32,562 answered taxa running.
- 2026-12-02: GBIF matched (`dev/126 gbif`, 151 s, 4 concurrent requests, names only): species 99.85 % of 30,890, genera
  and families all; EXACT 32,493, FUZZY 23, HIGHERRANK 46 (kept as ToL's name, empty key); 139 ToL species are GBIF
  synonyms and take the accepted name and key (several ToL species can share one, e.g. *Atteva aurea* and *A.
  pustulella* both become *Atteva punctella* Cramer, 1782). `/data/au761367/benchmarks/tol_backoff/gbif_names.parquet`.
- 2026-12-02: mt scored the policy on Flemming's trap crops (prediction 4 right); RESOLVED.
- 2026-12-03: every taxon's threshold as one table, `/data/au761367/benchmarks/tol_backoff/tol_thresholds.parquet`
  (`dev/126 thresholds`; shipped in the AMI zip). Own thresholds: 30,762 species, 4,450 genera, 1,045 families, 292
  orders, 66 classes, 27 phyla, 6 kingdoms; the rest take their rank's pooled threshold (kingdom's is inf, so a
  kingdom with fewer than 30 validation images reaching it is never answered).
