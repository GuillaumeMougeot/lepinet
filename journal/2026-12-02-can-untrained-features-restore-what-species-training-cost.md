# Can untrained features restore what species training cost?

**Kind:** research · **Status:** RESOLVED (2026-12-02): yes when a classifier is trained on the target labels (NeWT:
v2 86.5 to 88.2, context 69.8 to 87.0, level with BioCLIP-2), no for nearest-class-mean few-shot (v2 77.9 to 75.8 at
5-shot: the untrained half dilutes the species signal). Opened after the run, so there was no written prediction.

## The question

The owner (2026-12-02), on the BioCLIP-2 suite: would the specialisation toolbox compensate where ToL trails (Plankton,
PlantVillage, Camera Trap, NeWT context)? The toolbox's main tool, a light head fitted on the target's labels, is what
the suite's protocols already do; what it could add is general features. ToL v2's training cost 16.6 points of NeWT
context from its DINOv3 start ([v1 v2 entry](2026-12-01-why-does-tol-v2-trail-v1-on-bioclip-2s-benchmarks.md)), so: join
each model's embedding with an untrained DINOv3 trunk's features, and run the same protocols (BioCLIP-2 too, to be fair).

## Method

- Stored embeddings only (`data/bioclip2_suite/emb`), CPU, minutes. Pairs: v2 final with untrained ViT-L/16 (its start),
  v1 with untrained ConvNeXt-L (its start), BioCLIP-2 with untrained ViT-L/16.
- **NeWT** (dev/116 `newt` protocol verbatim, 3 runs): each part L2-normalised, concatenated, then the protocol (centre
  on the train mean, normalise, standardise, SVC with a 100-draw search).
- **Few-shot** (SimpleShot, 5 folds): each part centred on the support mean and L2-normalised separately, then
  concatenated (equal weight on the centred residuals), nearest class mean. With one part this is exactly dev/116's
  `simpleshot_bioclip` (v2 alone reproduces 77.93).
- A first few-shot version normalised each part before the protocol's centring. A part whose vectors share a large
  common direction (v1's leaky-ReLU embedding, BioCLIP-2's) then shrank after centring and the other part dominated:
  v1 plus ConvNeXt-L fell to 46.8 on Insects. That was the measurement, fixed above.
  (`data/bioclip2_suite/concat/`: `newt.csv`, `fewshot_percentred.csv`; scripts in the session scratchpad.)

## Results

| | v2 | v2 + ViT-L | v1 | v1 + ConvNeXt-L | BioCLIP-2 | BioCLIP-2 + ViT-L |
|---|---|---|---|---|---|---|
| NeWT | 86.5 | **88.2** | 86.9 | 86.7 | 88.9 | **89.2** |
| NeWT context | 69.8 | **87.0** | 77.6 | 79.9 | 76.4 | 87.0 |
| NeWT gestalt | 74.0 | **86.7** | 76.5 | 82.5 | 83.8 | 88.0 |
| NeWT counting | 67.2 | 72.8 | 66.5 | 71.5 | 74.0 | 78.0 |
| 5-shot, mean of 9 | **77.9** | 75.8 | **78.0** | 72.4 | **76.9** | 74.2 |
| 1-shot, mean of 9 | **63.2** | 56.8 | **61.9** | 55.8 | **61.3** | 55.1 |
| PlantVillage, 5-shot | 80.9 | **85.5** | 88.1 | 85.3 | 84.1 | 86.7 |
| Plankton, 5-shot | 49.8 | **51.9** | 58.1 | 49.1 | 51.3 | 52.2 |

- **With a trained classifier, the general features come back.** The untrained ViT-L restores v2's NeWT context
  (69.8 to 87.0) and gestalt (74.0 to 86.7); joined, v2 reaches 88.2, level with BioCLIP-2's 88.9.
- **With nearest class means, joining costs species accuracy.** v2 at 5-shot: Fungi 87.4 to 77.3, Insects 90.2 to
  83.2, Rare Species 82.8 to 77.3. The untrained half carries little species signal (Insects 20.3 alone) and, at equal
  weight, adds distance that is not species. It gains where the label is not a species: PlantVillage +4.6, Plankton +2.1.
- So the information species training removed from v2's embedding is still in the untrained trunk, and a model that
  kept both would not have to choose. A classifier can only use it when it is trained to weight the two halves.

## What this changes

- **Toolbox:** for a downstream task with labels (a linear probe, a small head), give the head both ToL's embedding and
  the untrained DINOv3 features. For few-shot nearest-mean, use ToL's embedding alone on species tasks.
- **v3:** it argues for keeping general features inside the model (distillation to the frozen DINOv3 trunk, or replay
  of general images as BioCLIP-2 does) so one embedding serves both, rather than shipping two trunks.
