## Getting the files

```bash
pip install onnxruntime numpy pillow safetensors huggingface_hub
hf download gmougeot/family-effnetv2s-v1 --local-dir family-effnetv2s-v1
cd family-effnetv2s-v1
```

## Predict a folder of crops

The model expects **one object per image**: crops cut from trap images by a detector, not whole
trap images.

```bash
python predict.py my_crops/ --csv predictions.csv
```

`predictions.csv` has one row per crop: the top family, order, class, phylum and kingdom, each with
its probability, then Kim Bjerge's category (`kim17`) and its probability. A label is a lineage,
kingdom to family: `Animalia|Arthropoda|Insecta|Lepidoptera|Noctuidae`. Two labels are not taxa:
`Other` (debris, blur, egg batches and other crops with no organism to name) and `trap vegetation`
(leaf fragments, petals and other plant material on the trap). Trap vegetation is a plant, so its
kingdom is Plantae, but too fragmentary to name a family; and photos of whole plants, which the 704
plant families learned, do not look like it. Add `--top 3` to print three candidates per
rank.

## Framing: how the crop is fitted to a square

The network reads a square. `--framing` sets how a crop becomes one:

| `--framing` | what it does | moth crops, family top-1 |
|---|---|---|
| `crop` | the largest centred square: cuts the ends of the long side | 0.858 |
| `margin` (default) | adds a margin of 25 % on every side in the colour of the crop's border, then the centred square | **0.927** |
| `square` | pads the short side to a square in the colour of the crop's border | not measured |

Moth crops: 47,905 crops from 12 light traps in Denmark, identified by an expert. Use `margin` for
crops cut tightly around the detector's box; `square` suits crops that already include a margin.
The head for Kim Bjerge's categories (`kim17`, below) was fitted on margin-framed crops: keep the
default when you use that output.

## Kim Bjerge's 16 categories

Two outputs sort every crop into one of the 16 broad categories of Kim Bjerge's MCC24 dataset, or
Other: Araneae, Coleoptera, Diptera Brachycera, Diptera Nematocera, Diptera Tipulidae, Diptera
Trichocera, Ephemeroptera, Hemiptera, Hymenoptera Other, Hymenoptera Vespidae, Lepidoptera Macros,
Lepidoptera Micros, Neuroptera, Opiliones, Trichoptera, Vegetation.

- **`kim17`, for trap crops.** A small linear head (the 3,062 family scores in, 16 out) trained on
  Kim's 125,123 crops from three Danish sites, with the labels of his dataset; it is the only part
  of this release trained on human labels. It saw margin-framed crops: keep the default framing. Other's probability is the sum of the probabilities of the Other class and of every
  family outside the 16; the 16 categories share the rest in the head's proportions, except that
  Lepidoptera Macros and Micros, a split Kim draws by family, share theirs in the map's proportions.
- **`kim17_map`, for photos.** Not a head: a fixed table that puts each of the 3,062 families
  in one category, by its place in the taxonomy. A category's probability is the sum of its
  families' probabilities. Nothing is trained.

| measured on | `kim17` | `kim17_map` |
|---|---|---|
| Kim's trap crops, each site left out of the fit, macro-F1 over 16 (mean of 3 sites) | **0.879** | 0.839 |
| AMI-Traps, moth or not, balanced accuracy (Central America / north-eastern America / western Europe) | 0.915 / 0.945 / 0.964 | 0.931 / 0.825 / 0.863 |
| AMI-Traps, Lepidoptera Macros or Micros, on moths with a known family | 0.843 / 0.945 / 0.942 | 0.873 / 0.942 / 0.937 |
| ToL photos in his 15 arthropod categories, macro-F1 | 0.584 | **0.891** |

AMI-Traps is the expert-labelled trap set of the AMI dataset (ECCV 2024); its labels name moths only,
so the other 14 categories are not tested outside Denmark. The released head was fitted on all three
of Kim's sites.

## Restrict the model to your taxa

If you know which taxa can occur at your site, give the model the list. It then answers only among
them, and the probabilities are renormalised over the list.

The list is a text file with one name per line, at any rank: a family (`Noctuidae`), an order
(`Lepidoptera`), a class (`Insecta`), and so on. An order keeps all of its families. Keep `Other` in
the list if crops with no organism can reach the model. The list does not change the `kim17` and
`kim17_map` outputs.

```bash
python predict.py my_crops/ --taxa my_taxa.txt --csv predictions.csv
```

The names the model does not know are printed. Names follow TreeOfLife-200M's taxonomy.

## In Python

```python
from predict import Release

release = Release(".")                                  # the trunk (trunk.onnx) and the head (heads/main)
results = release.predict(["crop.jpg"], top=3)          # per rank and kim17: [(label, probability), ...]
features, embedding = release.embed(["crop.jpg"])       # the trunk alone
```

`features` (1,280 numbers per crop) are what the head reads: train your own classifier on them to
add categories of your own. `embedding` has unit length, so the dot product of two embeddings is
their cosine similarity.

## On a Raspberry Pi

`model.onnx` is the whole model as one graph: `uint8 [N, 3, 256, 256]` in, after the framing and the
square read described under Preprocessing; `embedding` and one `logits_<rank>` per rank out. It needs
only `onnxruntime`. Its speed on a Raspberry Pi 5 is not measured yet.
