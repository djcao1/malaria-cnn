"""Hyperparameter / ablation sweep: change one setting at a time from the baseline.

Every run uses src.train.train() on the train split and is scored on the val split only
(the test split is reserved for the single final evaluation). Results are appended to
results/sweep.csv, one row per run, for the report's sensitivity table. Runs already in
the CSV are skipped, so an interrupted sweep can just be restarted.

Usage:
  python -m src.sweep                         # all experiments
  python -m src.sweep --only lr_3e-4 no_bn    # a subset
  python -m src.sweep --list                  # show experiment names
"""

import argparse
import csv
import json
from pathlib import Path

from src.model import build_model, count_params
from src.train import train

# augment=False: the first 10 sweep runs were done before augmentation existed, so the baseline
# stays un-augmented and "augment" is one more single change on top of it.
BASELINE = {"lr": 1e-3, "dropout": 0.3, "channels": [32, 64, 128, 128], "batchnorm": True,
            "batch_size": 64, "weight_decay": 0.0, "augment": False}

# name -> settings that differ from BASELINE.
EXPERIMENTS = {
    "base":          {},
    "lr_3e-4":       {"lr": 3e-4},
    "lr_1e-4":       {"lr": 1e-4},
    "dropout_0":     {"dropout": 0.0},
    "dropout_0.5":   {"dropout": 0.5},
    "narrow":        {"channels": [16, 32, 64, 64]},
    "shallow":       {"channels": [32, 64, 128]},
    "no_bn":         {"batchnorm": False},
    "wd_1e-4":       {"weight_decay": 1e-4},
    "batch_128":     {"batch_size": 128},
    "augment":       {"augment": True},
}

FIELDS = ["name", "changed", "best_val_loss", "val_acc_at_best", "best_epoch", "epochs_run",
          "params", "seconds"]


def summarize_run(name: str, changes: dict, config: dict, history: list[dict]) -> dict:
    """One results row: the epoch with the lowest val loss is the one the checkpoint keeps."""
    best = min(history, key=lambda h: h["val_loss"])
    return {
        "name": name,
        "changed": json.dumps(changes) if changes else "baseline",
        "best_val_loss": round(best["val_loss"], 5),
        "val_acc_at_best": round(best["val_acc"], 5),
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "params": count_params(build_model(config)),
        "seconds": round(sum(h["seconds"] for h in history), 1),
    }


def done_runs(results_csv: Path) -> set[str]:
    if not results_csv.exists():
        return set()
    with open(results_csv) as f:
        return {row["name"] for row in csv.DictReader(f)}


def run_sweep(names, results_csv="results/sweep.csv", overrides: dict | None = None,
              verbose: bool = True) -> list[dict]:
    """Run the named experiments (skipping ones already in results_csv). Returns the new rows.

    `overrides` applies to every run (e.g. epochs, limit, paths) without counting as a change.
    """
    results_csv = Path(results_csv)
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    skip = done_runs(results_csv)
    rows = []
    for name in names:
        if name in skip:
            if verbose:
                print(f"skip {name} (already in {results_csv})")
            continue
        changes = EXPERIMENTS[name]
        config = {**BASELINE, **changes, **(overrides or {}), "run_name": f"sweep_{name}"}
        row = summarize_run(name, changes, config, train(config, verbose=verbose))
        rows.append(row)
        is_new = not results_csv.exists()
        with open(results_csv, "a", newline="") as f:  # append after each run so progress survives
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if is_new:
                writer.writeheader()
            writer.writerow(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), help="experiments to run")
    ap.add_argument("--list", action="store_true", help="print experiment names and exit")
    ap.add_argument("--results", default="results/sweep.csv")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="max images per split (smoke tests)")
    a = ap.parse_args()
    if a.list:
        for n, c in EXPERIMENTS.items():
            print(f"{n:12s} {c or 'baseline'}")
    else:
        overrides = {"epochs": a.epochs, "patience": a.patience, "limit": a.limit}
        run_sweep(a.only or list(EXPERIMENTS), a.results, overrides)
