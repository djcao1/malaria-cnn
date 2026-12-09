"""Build the small image sample used by project.ipynb (data/sample_cells.npz).

The full dataset (~350MB) is too big to ship, so this picks ~80 test-split cells:
  - random:         a class-balanced random draw (fair picture of typical performance)
  - confident_ok:   correct predictions the model was most sure about
  - false_pos:      uninfected cells the model most confidently called infected
  - false_neg:      infected cells the model most confidently called uninfected
  - borderline:     predictions closest to 0.5

Picks come from results/final_test_predictions.csv (written by src/evaluate.py --run-test), so
the full test set doesn't have to be re-run. Each image gets the same resize the model sees
(EVAL_TRANSFORM before ToTensor) and is stored as uint8 [N, 128, 128, 3].

Usage:
  python -m src.make_sample      # needs data/cell_images/ (see README)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms

from src.data import IMG_SIZE

N_RANDOM_PER_CLASS = 20
N_PER_GROUP = 10
MAX_MB = 2.0


def pick_sample(pred: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Return the chosen rows of the predictions table, with a 'category' column."""
    pred = pred.copy()
    correct = pred["y_true"] == pred["y_pred"]
    # how sure the model was of the class it picked
    pred["confidence"] = np.where(pred["y_pred"] == 1, pred["prob_infected"], 1 - pred["prob_infected"])

    groups = {
        "false_pos": pred[(pred["y_true"] == 0) & (pred["y_pred"] == 1)]
        .nlargest(N_PER_GROUP, "prob_infected"),
        "false_neg": pred[(pred["y_true"] == 1) & (pred["y_pred"] == 0)]
        .nsmallest(N_PER_GROUP, "prob_infected"),
        "borderline": pred.loc[(pred["prob_infected"] - 0.5).abs().nsmallest(N_PER_GROUP).index],
        "confident_ok": pd.concat([
            pred[correct & (pred["y_true"] == c)].nlargest(N_PER_GROUP // 2, "confidence")
            for c in (0, 1)
        ]),
    }
    taken = pd.concat(groups.values()).index
    rest = pred.drop(index=taken)
    groups["random"] = pd.concat([
        rest[rest["y_true"] == c].sample(N_RANDOM_PER_CLASS, random_state=seed) for c in (0, 1)
    ])
    return pd.concat([g.assign(category=name) for name, g in groups.items()])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default="results/final_test_predictions.csv")
    ap.add_argument("--data-dir", default="data/cell_images")
    ap.add_argument("--out", default="data/sample_cells.npz")
    args = ap.parse_args()

    sample = pick_sample(pd.read_csv(args.predictions))
    resize = transforms.Resize((IMG_SIZE, IMG_SIZE))
    images = np.stack([
        np.asarray(resize(Image.open(Path(args.data_dir) / p).convert("RGB")), dtype=np.uint8)
        for p in sample["path"]
    ])

    np.savez_compressed(
        args.out,
        images=images,
        labels=sample["y_true"].to_numpy(np.int64),
        saved_prob=sample["prob_infected"].to_numpy(np.float32),
        paths=sample["path"].to_numpy(str),
        category=sample["category"].to_numpy(str),
    )
    mb = Path(args.out).stat().st_size / 1e6
    print(f"Saved {args.out}: {len(sample)} images, {mb:.2f} MB")
    print(sample["category"].value_counts().to_string())
    assert mb <= MAX_MB, f"sample is {mb:.2f} MB, over the {MAX_MB} MB budget"


if __name__ == "__main__":
    main()
