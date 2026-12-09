# Malaria Cell Image Classification (CS 184A/284A)

A CNN that classifies single red blood cell images as **Parasitized (1)** or **Uninfected (0)**. It reaches 96.3% accuracy on held-out test patients.
Team: Derek Cao (preprocessing), Daniel Pulikkottil (model, training, tuning), Haemin Kim (evaluation, visualization, integration).

**Start here:** `project.ipynb` (or `project.html` to read it without running anything). It loads the trained model, runs it on a small sample of test images, and shows where it works well and where it fails. It runs in a few seconds on CPU and does **not** need the full dataset.

```bash
pip install -r requirements.txt
jupyter notebook project.ipynb        # or: jupyter nbconvert --to html --execute project.ipynb
```

## Files

| File | Description |
|------|-------------|
| `README.md` | This file: project overview, how to run, and a one-line description of every file. |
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

## Reproducing everything (optional, needs the full dataset)

The full dataset is [Cell Images for Detecting Malaria](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria) (~350MB, not in this repo):

```bash
kaggle datasets download -d iarunava/cell-images-for-detecting-malaria -p data
unzip -q data/cell-images-for-detecting-malaria.zip -d data   # -> data/cell_images/{Parasitized,Uninfected}/

python -m src.data                       # rebuild data/splits.csv (already committed)
python -m src.train --run-name baseline  # train (cuda -> mps -> cpu picked automatically); see -h for flags
python -m src.sweep                      # hyperparameter sweep -> results/sweep.csv
python -m src.evaluate --run-test        # test-set metrics + plots -> results/
python -m src.make_sample                # rebuild the notebook's sample
pytest -q                                # unit tests (synthetic data, no download needed)
```
