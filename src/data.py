"""Basic preprocessing for the Kaggle malaria cell images dataset.

Steps:
  1. Find every image under data/cell_images/{Parasitized,Uninfected}
  2. Skip corrupted/unreadable files, label it (Parasitized = 1, Uninfected = 0) and get its patient/slide ID from the filename
  3. Split 70/15/15 so each patient's cells stay in one set and classes stay balanced
  4. Save the split to data/splits.csv so the whole team uses the same split
  5. Build PyTorch DataLoaders that resize to 128x128 and scale pixels to [0, 1]
     (training images also get random flips/rotations; val/test don't)

Usage:
  python -m src.data --data-dir data/cell_images     # build splits.csv and sanity-check a batch
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASSES = {"Uninfected": 0, "Parasitized": 1}
IMG_SIZE = 128
SEED = 42


def patient_id(filename: str) -> str:
    """Slide/patient ID from a filename, e.g. 'C100P61ThinF_IMG_..._cell_162.png' -> 'C100'.

    Falls back to everything before '_IMG' if the name doesn't start with C<number>.
    """
    m = re.match(r"(C\d+)", filename)
    return m.group(1) if m else filename.split("_IMG")[0]


def is_valid_image(path: Path) -> bool:
    """True if the file opens as an image and isn't truncated/corrupted."""
    try:
        with Image.open(path) as img:
            img.verify()          # checks file integrity without decoding all pixels
        with Image.open(path) as img:
            img.load()            # verify() misses some truncated files, so fully decode too
        return True
    except Exception:
        return False


def build_index(data_dir: Path) -> pd.DataFrame:
    """One row per image: path (relative to data_dir), label, patient. Skips corrupted images."""
    rows, bad = [], []
    for cls, label in CLASSES.items():
        # Only top-level PNGs: the Kaggle zip also has a duplicate nested cell_images/ folder
        # and Thumbs.db files, which this skips.
        for p in sorted((data_dir / cls).glob("*.png")):
            if not is_valid_image(p):
                bad.append(f"{cls}/{p.name}")
                continue
            rows.append({"path": f"{cls}/{p.name}", "label": label, "patient": patient_id(p.name)})
    print(f"Corrupted/unreadable images removed: {len(bad)}")
    for b in bad:
        print(f"  - {b}")
    if not rows:
        raise FileNotFoundError(f"No images found in {data_dir}/{{Parasitized,Uninfected}}")
    return pd.DataFrame(rows)


def make_splits(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Patient-grouped, class-balanced ~70/15/15 split.

    Splits into 20 folds with StratifiedGroupKFold (each fold ~5%, no patient in two folds),
    then assigns 3 folds to test, 3 to val, and 14 to train.
    """
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    df = df.copy()
    df["split"] = "train"
    for fold, (_, idx) in enumerate(sgkf.split(df, df["label"], groups=df["patient"])):
        if fold < 3:
            df.loc[df.index[idx], "split"] = "test"
        elif fold < 6:
            df.loc[df.index[idx], "split"] = "val"
    return df


# Val/test: resize + ToTensor (ToTensor scales pixels to [0, 1]).
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

# Train: same, plus random flips/rotations. Cells have no "up", so these don't change the label.
# fill=0 pads rotated corners with black, matching the existing background.
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(degrees=180, fill=0),
    transforms.ToTensor(),
])


class MalariaDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir="data/cell_images", transform=EVAL_TRANSFORM):
        self.paths = [str(Path(data_dir) / p) for p in df["path"]]
        self.labels = df["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        # float label with shape [1] so it matches the model's single logit for BCEWithLogitsLoss
        return self.transform(img), torch.tensor([self.labels[i]], dtype=torch.float32)


def get_dataloaders(splits_csv="data/splits.csv", data_dir="data/cell_images",
                    batch_size=64, num_workers=2, augment=True):
    """Returns {'train': ..., 'val': ..., 'test': ...} DataLoaders.

    Only train is shuffled and (if augment=True) augmented. Val/test are never augmented.
    Set augment=False for the no-augmentation baseline.
    """
    df = pd.read_csv(splits_csv)
    train_tf = TRAIN_TRANSFORM if augment else EVAL_TRANSFORM
    return {
        split: DataLoader(
            MalariaDataset(df[df["split"] == split], data_dir,
                           transform=train_tf if split == "train" else EVAL_TRANSFORM),
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
        )
        for split in ["train", "val", "test"]
    }


def summarize(df: pd.DataFrame):
    print(f"Total images: {len(df)}  |  patients: {df['patient'].nunique()}")
    for split in ["train", "val", "test"]:
        s = df[df["split"] == split]
        print(f"  {split:5s}: {len(s):6d} images ({len(s) / len(df):5.1%}), "
              f"{s['patient'].nunique():4d} patients, infected = {s['label'].mean():.1%}")
    # A patient should never show up in more than one split
    leaks = df.groupby("patient")["split"].nunique().gt(1).sum()
    print(f"  patients in >1 split: {leaks}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/cell_images")
    ap.add_argument("--out", default="data/splits.csv")
    args = ap.parse_args()

    df = make_splits(build_index(Path(args.data_dir)))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved {args.out}")
    summarize(df)

    x, y = next(iter(get_dataloaders(args.out, args.data_dir, batch_size=8, num_workers=0)["train"]))
    print(f"Sample batch: x {tuple(x.shape)}, range [{x.min():.2f}, {x.max():.2f}] | y {tuple(y.shape)}")