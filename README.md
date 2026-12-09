# Malaria Cell Image Classification (CS 184A/284A)

CNN that classifies red blood cell images as **Parasitized (1)** or **Uninfected (0)**. It reaches 96.3% accuracy on held-out test patients.

Team: Derek Cao (preprocessing), Daniel Pulikkottil (model + training + tuning), Haemin Kim (evaluation + visualization + integration)

**Start here:** `project.ipynb` (or `project.html` to read it without running anything). It loads the trained model, runs it on a small sample of test images, and shows where it works well and where it fails. It runs in a few seconds on CPU and does **not** need the full dataset.

## Files

| File | Description |
|------|-------------|
| `README.md` | This file: project overview, setup and usage instructions, and a one-line description of every file. |
| `project.ipynb` | Demo notebook: loads the trained CNN, predicts on sample test cells, shows good and bad examples and the training/tuning results (runs in under 1 min). |
| `project.html` | HTML export of `project.ipynb` with the outputs of every cell. |
| `requirements.txt` | Python packages needed to run the notebook and the code in `src/`. |
| `.gitignore` | Keeps the full dataset, checkpoints, and caches out of git. |
| `data/sample_cells.npz` | 80 test-split cell images (128×128 RGB) with labels and saved predictions; the data used by the notebook. |
| `data/splits.csv` | Patient-grouped 70/15/15 train/val/test assignment for all 27,558 images (path, label, patient, split). |
| `models/final.pt` | Final trained CNN checkpoint (weights + architecture config), loaded with `src.model.load_model`. |
| `models/final_config.json` | Every training setting used to produce `models/final.pt`. |
| `results/final_test_metrics.csv` | Final model's test-set accuracy, precision, recall, F1, and confusion-matrix counts. |
| `results/final_test_predictions.csv` | Final model's predicted probability for each of the 4,107 test images. |
| `results/final_history.csv` | Per-epoch train/val loss and accuracy of the final model. |
| `results/sweep.csv` | Hyperparameter sweep results: one row per setting, scored on validation data only. |
| `results/seeds.csv` | Top sweep settings retrained with 3 random seeds, to measure run-to-run noise. |
| `results/confusion_matrix.png` | Confusion matrix of the final model on the test set. |
| `results/training_curves.png` | Loss and accuracy curves per epoch for the final model. |
| `results/parameter_comparisons.png` | Validation loss for each hyperparameter sweep setting. |
| `src/__init__.py` | Makes `src` an importable package. |
| `src/data.py` | Preprocessing: validates images, builds the patient-grouped split, defines the Dataset, transforms, and DataLoaders. |
| `src/model.py` | CNN architecture, checkpoint save/load, and the `predict()` helper. |
| `src/train.py` | Training loop with early stopping on validation loss and checkpointing (CLI: `python -m src.train`). |
| `src/sweep.py` | Runs the one-change-at-a-time hyperparameter/ablation sweep and writes `results/sweep.csv`. |
| `src/evaluate.py` | Evaluates the final model on the test set once and makes the result plots in `results/`. |
| `src/make_sample.py` | Builds `data/sample_cells.npz` (random, confident, wrong, and borderline test cells) for the notebook. |
| `src/tests/conftest.py` | Pytest fixture that writes a tiny synthetic image dataset, so tests don't need the real data. |
| `src/tests/test_model.py` | Tests for the model: output shape, size budget, config handling, checkpoint round-trip, overfitting one batch, `predict()`. |
| `src/tests/test_sweep.py` | Tests for the sweep: every experiment builds a valid model, one result row per run, resuming skips finished runs. |
| `src/tests/test_train.py` | Tests for training: checkpoint/history output, early stopping, learning a synthetic task, `--limit`, CLI flags. |

## Setup

```bash
git clone <repo-url>
cd malaria-cnn
pip install -r requirements.txt
```

## Run the demo notebook

No dataset download needed: the notebook only uses `models/final.pt`, `data/sample_cells.npz`, and `results/`.

```bash
jupyter notebook project.ipynb
# or run it headless and rebuild the HTML version:
jupyter nbconvert --to notebook --execute --inplace project.ipynb
jupyter nbconvert --to html project.ipynb
```

## Get the data

Only needed for preprocessing, training, or evaluation.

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

The final model (`models/final.pt`) is the baseline config, seed 1 (val acc 94.9%). `results/seeds.csv`
shows base / dropout-0 / augment over 3 seeds as a seed-noise check.

## Evaluation

```bash
python -m src.evaluate             # plots from saved results (sweep, training curves, confusion matrix)
python -m src.evaluate --run-test  # evaluate models/final.pt on the test set once
```

Outputs go to `results/` (see the file table above). Test accuracy: 96.3%, precision 0.965, recall 0.957.

## Using a trained model (evaluation / notebook)

```python
from src.data import get_dataloaders
from src.model import load_model, predict

model = load_model("models/final.pt")                       # final model (in git); rebuilds the architecture
probs, labels = predict(model, get_dataloaders()["val"])    # 1-D numpy arrays; probs = sigmoid(logits)
preds = (probs >= 0.5).astype(int)                          # 1 = infected
```

## Notebook sample

```bash
python -m src.make_sample    # rebuilds data/sample_cells.npz from results/final_test_predictions.csv
```

## Tests

```bash
pytest -q    # tests live in src/tests/; uses tiny synthetic images, no dataset needed
```
