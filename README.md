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

## Training

```bash
python -m src.train --run-name smoke --limit 512 --epochs 1   # quick check (~1 min)
python -m src.train --run-name baseline                        # full run, early-stops on val loss
```

Device is picked automatically (cuda -> mps -> cpu). Useful flags: `--lr`, `--batch-size`, `--epochs`,
`--patience`, `--dropout`, `--channels 32,64,128,128`, `--no-batchnorm`, `--weight-decay`,
`--no-augment` (train-set flips/rotations are on by default). See `python -m src.train -h`.

Each run writes to `checkpoints/<run-name>/` (not in git):

| file | contents |
|------|----------|
| `best.pt` | checkpoint with the lowest val loss (weights + architecture config, ~1MB) |
| `history.csv` | per epoch: `epoch, train_loss, train_acc, val_loss, val_acc, seconds` (for training curves) |
| `config.json` | every setting used for the run |

The test split is never touched during training.

## Hyperparameter sweep

```bash
python -m src.sweep --list            # experiment names
python -m src.sweep                   # run all (one change at a time from the baseline)
python -m src.sweep --only lr_3e-4    # run some
```

The sweep baseline has augmentation **off** (the first 10 runs predate it); `augment` is one more
single change on top. Scores each run on **val only** and appends a row to `results/sweep.csv`
(`name, changed, best_val_loss, val_acc_at_best, best_epoch, epochs_run, params, seconds`).
Finished experiments are skipped on re-run, so an interrupted sweep can just be restarted.

## Using a trained model (evaluation / notebook)

```python
from src.data import get_dataloaders
from src.model import load_model, predict

model = load_model("models/final.pt")                       # final model (in git); rebuilds the architecture
probs, labels = predict(model, get_dataloaders()["val"])    # 1-D numpy arrays; probs = sigmoid(logits)
preds = (probs >= 0.5).astype(int)                          # 1 = infected
```

## Tests

```bash
pytest -q    # uses tiny synthetic images, no dataset needed
```

## Repo layout

```
src/data.py        preprocessing, split, Dataset, DataLoaders  (Derek)
src/model.py       CNN, checkpoint save/load, predict()         (Daniel)
src/train.py       training loop, early stopping, checkpoints   (Daniel)
src/sweep.py       hyperparameter / ablation sweep              (Daniel)
src/evaluate.py    metrics + confusion matrix                   (Haemin) - TODO
tests/             pytest tests (synthetic data)                (Daniel)
data/splits.csv    shared train/val/test split
results/sweep.csv  sweep results (val metrics per experiment)
results/seeds.csv  base / dropout-0 / augment over 3 seeds (seed noise check)
models/final.pt    final model: baseline config, seed 1 (val acc 94.9%)
results/final_history.csv  per-epoch train/val loss + acc of the final model (training curves)
```

