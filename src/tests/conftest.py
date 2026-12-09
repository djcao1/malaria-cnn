"""Shared fixtures: a tiny synthetic dataset so tests don't need the real Kaggle images."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image


@pytest.fixture
def synthetic_data(tmp_path):
    """Writes small PNGs to tmp/cell_images/{Parasitized,Uninfected} and a matching splits.csv.

    'Parasitized' images get a dark blob in the middle so the classes are learnable.
    Returns (splits_csv_path, data_dir_path).
    """
    rng = np.random.default_rng(0)
    data_dir = tmp_path / "cell_images"
    rows = []
    for cls, label in [("Uninfected", 0), ("Parasitized", 1)]:
        (data_dir / cls).mkdir(parents=True)
        for i in range(24):
            img = np.full((40, 40, 3), 200, np.uint8) + rng.integers(0, 30, (40, 40, 3), dtype=np.uint8)
            if label:
                img[15:25, 15:25] = 40
            name = f"C{i}_IMG_cell_{i}.png"
            Image.fromarray(img).save(data_dir / cls / name)
            split = "train" if i < 16 else ("val" if i < 20 else "test")
            rows.append({"path": f"{cls}/{name}", "label": label, "patient": f"C{i}", "split": split})
    csv = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv, data_dir
