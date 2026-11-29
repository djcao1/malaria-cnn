"""Evaluate the final malaria CNN and plot the hyperparameter sweep.

Outputs in results/:
  parameter_comparisons.png   validation loss for each sweep setting
  final_test_predictions.csv  one row per test image
  final_test_metrics.csv      test metrics and confusion matrix counts
  confusion_matrix.png        confusion matrix for the final model
  training_curves.png         loss & accuracy graph for each epoch

Usage:
  python -m src.evaluate             # plot sweep results and use saved predictions
  python -m src.evaluate --run-test  # evaluate models/final.pt once
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data import get_dataloaders
from src.model import get_device, load_model, predict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = PROJECT_ROOT / "models" / "final.pt"
DATA_DIR = PROJECT_ROOT / "data" / "cell_images"
SPLITS_CSV = PROJECT_ROOT / "data" / "splits.csv"
RESULTS = PROJECT_ROOT / "results"
PREDICTIONS_CSV = RESULTS / "final_test_predictions.csv"


def run_test():
    if PREDICTIONS_CSV.exists():
        raise SystemExit("Test predictions already exist. Run without --run-test.")

    loaders = get_dataloaders(
        splits_csv=SPLITS_CSV,
        data_dir=DATA_DIR,
        num_workers=0,
    )
    test_loader = loaders["test"]
    model = load_model(CHECKPOINT, device=get_device())
    probs, labels = predict(model, test_loader)

    # The test loader keeps the images in dataset order.
    paths = [Path(p).relative_to(DATA_DIR).as_posix() for p in test_loader.dataset.paths]
    predictions = pd.DataFrame({
        "path": paths,
        "y_true": labels.astype(int),
        "prob_infected": probs,
        "y_pred": (probs >= 0.5).astype(int),
    })
    predictions.to_csv(PREDICTIONS_CSV, index=False)
    return predictions


def save_metrics_and_matrix(predictions):
    y_true = predictions["y_true"]
    y_pred = predictions["y_pred"]

    # 0 = Uninfected, 1 = Parasitized
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    scores = {
        "test_images": len(predictions),
        "threshold": 0.5,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }
    metrics = pd.DataFrame([scores])
    metrics.to_csv(RESULTS / "final_test_metrics.csv", index=False)
    print(metrics.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(5, 4))
    display = ConfusionMatrixDisplay(cm, display_labels=["Uninfected", "Parasitized"])
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Final model on the test set")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=200)
    plt.close(fig)


def plot_parameter_comparisons():
    sweep = pd.read_csv(RESULTS / "sweep.csv").set_index("name")

    # Each pair gives the run name in sweep.csv and its label on the plot.
    groups = {
        "Learning rate": [
            ("lr_1e-4", "0.0001"), ("lr_3e-4", "0.0003"), ("base", "0.001"),
        ],
        "Dropout": [
            ("dropout_0", "0.0"), ("base", "0.3"), ("dropout_0.5", "0.5"),
        ],
        "CNN architecture": [
            ("base", "Baseline"), ("narrow", "Narrow"), ("shallow", "Shallow"),
        ],
        "Batch normalization": [("base", "On"), ("no_bn", "Off")],
        "Weight decay": [("base", "0"), ("wd_1e-4", "0.0001")],
        "Batch size": [("base", "64"), ("batch_128", "128")],
    }

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)

    for ax, (title, runs) in zip(axes.flat, groups.items()):
        names, labels = zip(*runs)
        losses = sweep.loc[list(names), "best_val_loss"]
        colors = ["gray" if name == "base" else "steelblue" for name in names]

        ax.scatter(labels, losses, color=colors, s=60)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.margins(x=0.3)

    for ax in axes[:, 0]:
        ax.set_ylabel("Best validation loss")

    fig.suptitle("Hyperparameter sweep (gray = baseline, lower is better)")
    fig.tight_layout()
    fig.savefig(RESULTS / "parameter_comparisons.png", dpi=200)
    plt.close(fig)

def plot_training_curves():
    """Plot training and validation loss and accuracy for each epoch."""
    history = pd.read_csv(RESULTS / "final_history.csv")
    epochs = history["epoch"]
    best_epoch = history.loc[history["val_loss"].idxmin(), "epoch"]

    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 4), sharex=True)

    loss_ax.plot(epochs, history["train_loss"], label="Train")
    loss_ax.plot(epochs, history["val_loss"], label="Validation")
    loss_ax.set_title("Loss")
    loss_ax.set_ylabel("Binary cross-entropy")

    acc_ax.plot(epochs, history["train_acc"] * 100, label="Train")
    acc_ax.plot(epochs, history["val_acc"] * 100, label="Validation")
    acc_ax.set_title("Accuracy")
    acc_ax.set_ylabel("Accuracy (%)")

    for ax in (loss_ax, acc_ax):
        ax.axvline(best_epoch, color="gray", linestyle="--",
                   label=f"Best checkpoint (epoch {best_epoch})")
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()

    fig.tight_layout()
    fig.savefig(RESULTS / "training_curves.png", dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-test", action="store_true",
                        help="Run the final model on the test images.")
    args = parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    plot_parameter_comparisons()
    plot_training_curves()

    if args.run_test:
        predictions = run_test()
    elif PREDICTIONS_CSV.exists():
        predictions = pd.read_csv(PREDICTIONS_CSV)
    else:
        print("Sweep plot saved. No saved test predictions.")
        raise SystemExit(0)

    save_metrics_and_matrix(predictions)