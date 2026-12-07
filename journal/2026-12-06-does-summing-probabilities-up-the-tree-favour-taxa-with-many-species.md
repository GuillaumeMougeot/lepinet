# Does summing probabilities up the tree favour taxa with many species?

**Kind:** research · **Status:** RESOLVED (2026-12-06): **slightly, and the sum is still the better answer.** ToL v2
sums species probabilities with no division by the number of subtaxa. On its 3.05 M test images, the top genus is
outside the top species' genus for 1.19 % of images (family 0.59 %, order 0.29 %), and in 80 % of those cases it
holds more species. There the summed answer is right more often than the top species' lineage (genus 31.4 % against
27.7 %, order 32.5 % against 27.6 %). Taxa with 100 or more species are predicted 1.3 % more often than they occur,
single-species genera 2.9 % less. The cross-branch order rows on the AMI ERDA crops come from a different model.

## Answer

Measured on v2's stored test predictions (`/data/au761367/benchmarks/tol_backoff/test.parquet`, top 3 per rank from
`dev/126 probs`), with the release head's parent arrays for the tree. This ran before a prediction was written down.

| rank | top taxon outside the top child's lineage | right there: summed top / top child's parent | median species, summed top / child's parent | summed top has more species |
|---|---|---|---|---|
| genus | 1.19 % | 31.4 % / 27.7 % | 23 / 6 | 80.2 % |
| family | 0.59 % | 29.2 % / 28.6 % | 322 / 101 | 79.5 % |
| order | 0.29 % | 32.5 % / 27.6 % | 3,586 / 472 | 71.9 % |
| class | 0.18 % | 39.9 % / 35.1 % | 75,131 / 4,053 | 91.8 % |
| phylum | 0.04 % | 43.8 % / 35.0 % | | |
| kingdom | 0.04 % | 56.9 % / 35.3 % | | |

"Top child's parent" is the taxon at rank r that contains the top taxon at rank r - 1 (the top species' genus, the
top genus' family, ...). The comparison is over images whose top taxa disagree in this way, and whose true taxon is
in the head.

Predicted count / true count of each taxon, test images with a true label, binned by the species under the taxon:

| rank | 1 species | 2-4 | 5-19 | 20-99 | 100 or more |
|---|---|---|---|---|---|
| genus | 0.971 | 0.988 | 1.001 | 1.010 | 1.013 |
| family | 0.952 | 0.968 | 0.983 | 0.997 | 1.003 |
| order | 0.961 | 0.964 | 0.966 | 0.986 | 1.001 |

What this means:
- **The mechanism the owner described exists.** When the top taxa disagree across ranks, the summed parent usually
  has many more species: mass spread thinly over many children adds up. It touches about 1 image in 100 at genus.
- **It is not a bias to remove.** Where it happens, the summed parent is right more often than the parent of the top
  child. If the probabilities are calibrated, the sum is the probability that the image belongs to the taxon.
  Dividing by the number of subtaxa (a mean instead of a sum) would no longer be a probability, the coarse ranks
  would stop adding up, and it would favour small taxa further than following the top child does. In training, each
  rank has its own cross-entropy on its summed probabilities (`docs/concepts.md`), so a sum that over-predicted large
  taxa would be pushed back at that rank's loss.
- **The residual skew is a few percent.** Large taxa are predicted 0-1.3 % more often than they occur, single-species
  taxa 3-5 % less. Two causes are confounded here (an inference, not separated): taxa with one species are mostly
  rare, and rare classes are under-predicted by any model; and the sampler draws species in proportion to the square
  root of their image count, so a taxon's prior in training grows with its number of species.

**The AMI ERDA order rows.** In `dev/124`'s output (RESULTS BT11), the order row comes from the joined linear head
over Kim's 16 categories and Other (v2's embedding with the untrained ViT-L/16's, kappa cut 4.095). The confident row
comes from v2's species head summed up the tree, answered at the back-off rank (RESULTS BK1). They are two models, so
an order row from another branch than the confident row is a disagreement between models, not a property of the sum.
Within v2, the species row and the confident row can also cross branches, by the 1.19 % above.

**The two ways to Kim's 16 categories, on his expert-labelled crops (owner, 2026-12-06: "measure the difference").**
Kim Bjerge's MCC24 (125,123 crops with a site, 16 categories, labelled by experts), padded read, each site scored on
its own and the mean of the three taken, as in RESULTS BT10. The matrix: v2's species probabilities summed into the
16 by dev/115's name mapping (Lepidoptera macro/micro by family, Diptera by infraorder, Plantae = Vegetation), argmax
over the 16, no training (`kim_final.npz`'s `mass`). The joined head: logistic regression on v2's embedding joined
with the untrained ViT-L/16's features, fitted on the two other sites' crops (`v2_plus_vitl_oof_site.npy`).

| macro-F1 over 16 (accuracy) | LV (62,848) | OH (23,193) | SS (39,082) | mean of 3 |
|---|---|---|---|---|
| v2 + matrix (no training) | 0.853 (0.926) | 0.753 (0.881) | 0.838 (0.848) | **0.815** |
| joined head (Kim's labels, other sites) | 0.896 (0.951) | 0.886 (0.965) | 0.898 (0.948) | **0.893** |

Per category, all crops pooled, F1 matrix / joined: Vegetation 0.418 / 0.914, Diptera Tipulidae 0.696 / 0.898,
Ephemeroptera 0.766 / 0.966, Lepidoptera Micros 0.932 / 0.986, Trichoptera 0.917 / 0.983, Neuroptera 0.924 / 0.991;
the matrix is level or ahead on Araneae 0.966 / 0.947, Hemiptera 0.949 / 0.931, Diptera Trichocera 0.370 / 0.311.
Lepidoptera or not, accuracy: matrix 0.969, joined 0.997. The matrix's losses are where trap crops look unlike ToL's
photos (leaves on a sheet, mayflies, crane flies), the domain gap again; the joined head has learned them from
Kim's labels. v2's mass outside the 16 is above 0.5 on 0.30 % of these crops.

## The question

The owner (2026-12-06), looking at the predictions on the 11 M ERDA crops: "the order predictions are sometimes
saying something not taxonomically aligned with the backoff prediction (from another branch of the ToL). Important
note: for the marginals (both training and prediction): did you normalize by the number of subtaxa per taxon to move
up into the hierarchy. I am scared that for instance if a genus contains most of the species, it can skew the genus
predictions, even though the predicted species is from another genus. It is okay to have cross cut predictions
(sometimes the correct genus is actual indeed another one from the wrongly predicted top 1 species) but it is less
okay to skew the prediction based on subtaxon populations. My example is valid for each levels indeed."

## Method

Script: `/tmp/claude-1426699072/-home-au761367-codes-lepinet/98c4d784-49fe-4596-bb58-426655bf23ad/scratchpad/skew.py`
(scratch; the method is all here). Per rank r from genus to kingdom: the top taxon t_r, the parent u_r of the top
taxon at rank r - 1, the rows where t_r differs from u_r, which of the two equals the true taxon, and the species
under each (counted through `parent.0` to `parent.5` of `heads/tol.safetensors`). Then predicted and true counts per
taxon at genus, family and order, binned by species per taxon. CPU, 4 cores, 14 columns of the parquet.
