# Malaria Cell Image Classification (CS 184A/284A)

CNN that classifies red blood cell images as **Parasitized (1)** or **Uninfected (0)**.

Team: Derek Cao (preprocessing), Daniel Pulikkottil (model + training + tuning), Haemin Kim (evaluation + visualization + integration)

## Setup

```bash
git clone <repo-url>
cd malaria-cnn
pip install -r requirements.txt
```

## Get the data

Dataset: [Cell Images for Detecting Malaria](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria) (27,558 images).

Using the Kaggle API (put your `kaggle.json` in `~/.kaggle/` first):

```bash
kaggle datasets download -d iarunava/cell-images-for-detecting-malaria -p data
unzip -q data/cell-images-for-detecting-malaria.zip -d data
```

You should end up with `data/cell_images/Parasitized/` and `data/cell_images/Uninfected/`.
(You can also download the zip manually from Kaggle and unzip it into `data/`.)

## Preprocessing

```bash
python -m src.data
```

This writes `data/splits.csv` (path, label, patient, split) and prints split stats.
**`splits.csv` is committed to the repo, so everyone trains and tests on the exact same split.**

Split: ~70/15/15 train/val/test, grouped by patient (no patient's cells appear in two sets), with classes balanced in each set.

## Using the data in training/eval code

```python
from src.data import get_dataloaders

loaders = get_dataloaders("data/splits.csv", data_dir="data/cell_images", batch_size=64)
for x, y in loaders["train"]:
    # x: [B, 3, 128, 128], floats in [0, 1]
    # y: [B, 1], float 0/1 -> use directly with nn.BCEWithLogitsLoss
    ...
```

## Repo layout

```
src/data.py        preprocessing, split, Dataset, DataLoaders  (Derek)
src/model.py       CNN                                          (Daniel) - TODO
src/train.py       training loop                                (Daniel) - TODO
src/evaluate.py    metrics + confusion matrix                   (Haemin) - TODO
data/splits.csv    shared train/val/test split
```

