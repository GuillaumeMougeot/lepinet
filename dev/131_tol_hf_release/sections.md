## Getting the files

The repository is private: you need a Hugging Face account in the AU-ECOS organisation and an access
token.

```bash
pip install onnxruntime numpy pillow safetensors   # onnxruntime-gpu instead, to use a GPU
hf auth login                                      # paste a token from huggingface.co/settings/tokens
hf download AU-ECOS/tol-v2 --local-dir tol-v2
cd tol-v2
```

## Predict a folder of images

```bash
python predict.py my_photos/ --csv predictions.csv
```

`predictions.csv` has one row per image: the top taxon and its probability at each rank, species to
kingdom. A label is a lineage, kingdom to species: `Animalia|Arthropoda|Insecta|Lepidoptera|Noctuidae|Agrotis|Agrotis_segetum`.
Add `--top 3` to print three candidates per rank, and `--trunk trunk_fp16.onnx` on a GPU.

## Restrict the model to your taxa

If you know which taxa can occur in your images, give the model the list. It then answers only among
them, and the probabilities are renormalised over the list.

The list is a text file with one name per line, at any rank: a species (`Agrotis segetum`), a genus
(`Agrotis`), a family (`Noctuidae`), an order (`Lepidoptera`), and so on. A genus or a family keeps all
of its species. A name used in two kingdoms can be given as the start of its lineage
(`Plantae|Tracheophyta`).

```bash
python predict.py my_photos/ --taxa my_taxa.txt --csv predictions.csv
```

The names the model does not know are printed. Names follow TreeOfLife-200M's taxonomy, so check those
for synonyms.

*Measured:* on 15,200 moth crops from light traps in Denmark (three rotated views averaged), species
top-1 rose from 0.767 with all 190,199 species to 0.836 with a north-European list of 1,936 species.

## In Python: the trunk and the head

```python
from predict import Release, restrict

release = Release(".")                                    # the trunk (trunk.onnx) and the head (heads/tol)
results = release.predict(["photo.jpg"], top=3)           # per image and rank: [(label, probability), ...]

head, missing = restrict(release.head, ["Noctuidae", "Bombus terrestris"])
results = release.predict(["photo.jpg"], top=3, head=head)

features, embedding = release.embed(["photo.jpg"])        # the trunk alone
```

`features` (1,024 numbers per image) are what the head reads. Use them to train your own classifier
on the frozen trunk. `embedding` has unit length, so the dot product of two embeddings is their cosine
similarity, for retrieval or comparing images.

## Specialising the model to your project

Beyond a taxon list, we have tested the following on our own data, ordered from least to most work.
They are not in this repository. If one would help your project, ask in the Community tab of this
repository, and tell us about your images and labels.

| what | what it does | what you need | measured on our data |
|---|---|---|---|
| taxon list (included) | answers only among the taxa that can occur | a list of names | trap crops: top-1 0.767 -> 0.836 |
| rotated views | averages the image and two copies rotated by 30 degrees | 3x the compute | trap crops: one view is 5 to 12 points lower in top-1 than three |
| back-off | answers at genus, family or above when the species is uncertain | nothing; our thresholds come from validation photos | test photos: 99.5 % answered, 95.2 % of answers right, 75 % at species |
| site prior | learns from unlabelled images which species are common at a site | unlabelled images from the site | trap crops, with a list: top-1 0.848 -> 0.898 |
| your own head | trains a new classifier on the frozen trunk's features | labelled images; a GPU helps | Lepidoptera photos: macro-F1 0.891 -> 0.909 |

Trap crops are moth crops from light traps in Denmark; test photos are the 3.05 M held-out images of
TreeOfLife-200M. The details are in the lepinet
[RESULTS](https://github.com/GuillaumeMougeot/lepinet/blob/main/RESULTS.md) file (TL14, BK1, Z25,
TL16).
