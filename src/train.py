"""Train the malaria CNN with BCEWithLogitsLoss + Adam.

Each epoch: train on the train split, evaluate on the val split, save the checkpoint with the
lowest val loss, stop early if val loss hasn't improved for `patience` epochs.
The test split is never used here (it's evaluated once, at the end, by src/evaluate.py).

Outputs in checkpoints/<run_name>/:
  best.pt       best-val-loss checkpoint (load with src.model.load_model)
  history.csv   epoch, train_loss, train_acc, val_loss, val_acc, seconds
  config.json   full config used for the run

Usage:
  python -m src.train --run-name baseline
  python -m src.train --run-name smoke --limit 512 --epochs 1      # quick check
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.data import get_dataloaders
from src.model import DEFAULT_CONFIG, build_model, count_params, get_device, save_checkpoint

TRAIN_DEFAULTS = {
    "run_name": "baseline",
    "out_dir": "checkpoints",
    "splits_csv": "data/splits.csv",
    "data_dir": "data/cell_images",
    "epochs": 30,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "patience": 5,
    "seed": 42,
    "augment": True,     # random flips/rotations on train only (src.data.TRAIN_TRANSFORM)
    "limit": None,       # if set, use at most this many images per split (smoke tests)
    "num_workers": None,  # None = 2 on cuda, 0 on mps/cpu (macOS respawns workers every epoch: slower)
    "device": "auto",
}
HISTORY_FIELDS = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def limited_splits_csv(splits_csv, limit: int, out_path: Path, seed: int) -> Path:
    """Write a copy of splits.csv with at most `limit` rows per split (class-stratified)."""
    df = pd.read_csv(splits_csv)
    per_class = max(1, limit // 2)
    parts = [g.sample(min(len(g), per_class), random_state=seed)
             for _, g in df.groupby(["split", "label"])]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts).to_csv(out_path, index=False)
    return out_path


def run_epoch(model, loader, loss_fn, device, optimizer=None) -> tuple[float, float]:
    """One pass over `loader`. Trains if an optimizer is given, otherwise just evaluates.

    Returns (mean loss, accuracy at threshold 0.5).
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(x)
            correct += ((logits >= 0).float() == y).sum().item()  # logit >= 0  <=>  sigmoid >= 0.5
            n += len(x)
    return total_loss / n, correct / n


def train(config: dict | None = None, verbose: bool = True) -> list[dict]:
    """Train a model with the given config (missing keys use defaults). Returns the epoch history."""
    cfg = {**TRAIN_DEFAULTS, **DEFAULT_CONFIG, **(config or {})}
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    run_dir = Path(cfg["out_dir"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    splits_csv = cfg["splits_csv"]
    if cfg["limit"]:
        splits_csv = limited_splits_csv(splits_csv, cfg["limit"], run_dir / "splits_subset.csv", cfg["seed"])
    workers = cfg["num_workers"]
    if workers is None:
        workers = 2 if device.type == "cuda" else 0
    loaders = get_dataloaders(splits_csv, cfg["data_dir"], cfg["batch_size"], workers,
                              augment=cfg["augment"])

    model = build_model(cfg).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if verbose:
        print(f"[{cfg['run_name']}] device={device} params={count_params(model):,} "
              f"train={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)} "
              f"augment={cfg['augment']}")

    history, best_loss, since_best = [], float("inf"), 0
    with open(run_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        for epoch in range(1, cfg["epochs"] + 1):
            start = time.time()
            train_loss, train_acc = run_epoch(model, loaders["train"], loss_fn, device, optimizer)
            val_loss, val_acc = run_epoch(model, loaders["val"], loss_fn, device)
            row = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                   "val_loss": val_loss, "val_acc": val_acc, "seconds": time.time() - start}
            history.append(row)
            writer.writerow(row)
            f.flush()

            improved = val_loss < best_loss
            if improved:
                best_loss, since_best = val_loss, 0
                save_checkpoint(run_dir / "best.pt", model, cfg, epoch, val_loss)
            else:
                since_best += 1
            if verbose:
                print(f"  epoch {epoch:2d}  train {train_loss:.4f}/{train_acc:.3f}  "
                      f"val {val_loss:.4f}/{val_acc:.3f}  {row['seconds']:.0f}s{'  *' if improved else ''}")
            if since_best >= cfg["patience"]:
                if verbose:
                    print(f"  early stop: no val improvement for {cfg['patience']} epochs")
                break
    return history


def parse_args(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default=TRAIN_DEFAULTS["run_name"])
    ap.add_argument("--out-dir", default=TRAIN_DEFAULTS["out_dir"])
    ap.add_argument("--splits-csv", default=TRAIN_DEFAULTS["splits_csv"])
    ap.add_argument("--data-dir", default=TRAIN_DEFAULTS["data_dir"])
    ap.add_argument("--epochs", type=int, default=TRAIN_DEFAULTS["epochs"])
    ap.add_argument("--batch-size", type=int, default=TRAIN_DEFAULTS["batch_size"])
    ap.add_argument("--lr", type=float, default=TRAIN_DEFAULTS["lr"])
    ap.add_argument("--weight-decay", type=float, default=TRAIN_DEFAULTS["weight_decay"])
    ap.add_argument("--patience", type=int, default=TRAIN_DEFAULTS["patience"])
    ap.add_argument("--seed", type=int, default=TRAIN_DEFAULTS["seed"])
    ap.add_argument("--limit", type=int, default=None, help="max images per split (smoke tests)")
    ap.add_argument("--num-workers", type=int, default=None, help="default: 2 on cuda, 0 otherwise")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--channels", default=",".join(map(str, DEFAULT_CONFIG["channels"])),
                    help="conv block widths, e.g. 32,64,128,128")
    ap.add_argument("--dropout", type=float, default=DEFAULT_CONFIG["dropout"])
    ap.add_argument("--hidden", type=int, default=DEFAULT_CONFIG["hidden"])
    ap.add_argument("--no-batchnorm", action="store_true")
    ap.add_argument("--no-augment", action="store_true", help="turn off train-set augmentation")
    a = ap.parse_args(argv)
    cfg = {k: v for k, v in vars(a).items() if k not in ("channels", "no_batchnorm", "no_augment")}
    cfg["channels"] = [int(c) for c in a.channels.split(",")]
    cfg["batchnorm"] = not a.no_batchnorm
    cfg["augment"] = not a.no_augment
    return cfg


if __name__ == "__main__":
    train(parse_args())
