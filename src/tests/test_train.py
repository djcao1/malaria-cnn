import pandas as pd

from src.model import load_model
from src.train import HISTORY_FIELDS, limited_splits_csv, parse_args, train


def _cfg(tmp_path, csv, data_dir, **kw):
    return {"splits_csv": str(csv), "data_dir": str(data_dir), "out_dir": str(tmp_path / "ckpt"),
            "run_name": "t", "batch_size": 8, "num_workers": 0, "device": "cpu",
            "channels": [8, 16], **kw}


def test_train_writes_checkpoint_and_history(tmp_path, synthetic_data):
    csv, data_dir = synthetic_data
    history = train(_cfg(tmp_path, csv, data_dir, epochs=2), verbose=False)
    run = tmp_path / "ckpt" / "t"
    assert len(history) == 2
    df = pd.read_csv(run / "history.csv")
    assert list(df.columns) == HISTORY_FIELDS and len(df) == 2
    assert (run / "config.json").exists()
    load_model(run / "best.pt")  # loads without needing the config separately


def test_early_stopping(tmp_path, synthetic_data):
    csv, data_dir = synthetic_data
    # lr=0 and no BatchNorm (its running stats would still move) -> model is frozen,
    # so val loss never improves after epoch 1 -> stops after 1 + patience epochs
    history = train(_cfg(tmp_path, csv, data_dir, epochs=10, lr=0.0, patience=2, batchnorm=False), verbose=False)
    assert len(history) == 3


def test_learns_synthetic_task(tmp_path, synthetic_data):
    csv, data_dir = synthetic_data
    history = train(_cfg(tmp_path, csv, data_dir, epochs=15, lr=3e-3, dropout=0.0), verbose=False)
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert max(h["val_acc"] for h in history) >= 0.875


def test_limit_subsets_every_split(tmp_path, synthetic_data):
    csv, _ = synthetic_data
    original = pd.read_csv(csv)
    out = pd.read_csv(limited_splits_csv(csv, 4, tmp_path / "sub.csv", seed=0))
    assert list(out.columns) == list(original.columns)
    assert out.groupby("split").size().max() <= 4
    assert (out.groupby("split")["label"].nunique() == 2).all()
    assert set(out["split"]) == {"train", "val", "test"}


def test_cli_parsing():
    cfg = parse_args(["--channels", "16,32", "--no-batchnorm", "--lr", "3e-4"])
    assert cfg["channels"] == [16, 32] and cfg["batchnorm"] is False and cfg["lr"] == 3e-4
    assert cfg["augment"] is True and parse_args(["--no-augment"])["augment"] is False


def test_augment_flag_reaches_dataloaders(tmp_path, synthetic_data):
    from src.data import EVAL_TRANSFORM, TRAIN_TRANSFORM
    import src.train as T
    csv, data_dir = synthetic_data
    seen = {}
    real = T.get_dataloaders

    def spy(*args, **kw):
        loaders = real(*args, **kw)
        seen[kw["augment"]] = (loaders["train"].dataset.transform, loaders["val"].dataset.transform)
        return loaders

    T.get_dataloaders = spy
    try:
        for aug in (True, False):
            train(_cfg(tmp_path, csv, data_dir, epochs=1, augment=aug), verbose=False)
    finally:
        T.get_dataloaders = real
    assert seen[True] == (TRAIN_TRANSFORM, EVAL_TRANSFORM)
    assert seen[False] == (EVAL_TRANSFORM, EVAL_TRANSFORM)
