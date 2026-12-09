import pandas as pd

from src.sweep import EXPERIMENTS, FIELDS, run_sweep


def _overrides(tmp_path, csv, data_dir):
    return {"splits_csv": str(csv), "data_dir": str(data_dir), "out_dir": str(tmp_path / "ckpt"),
            "epochs": 1, "batch_size": 8, "num_workers": 0, "device": "cpu"}


def test_sweep_writes_one_row_per_run_and_resumes(tmp_path, synthetic_data):
    csv, data_dir = synthetic_data
    results = tmp_path / "results" / "sweep.csv"
    ov = _overrides(tmp_path, csv, data_dir)

    rows = run_sweep(["base", "narrow"], results, ov, verbose=False)
    assert [r["name"] for r in rows] == ["base", "narrow"]
    df = pd.read_csv(results)
    assert list(df.columns) == FIELDS and len(df) == 2
    assert df.loc[df.name == "narrow", "params"].item() < df.loc[df.name == "base", "params"].item()
    assert (tmp_path / "ckpt" / "sweep_base" / "best.pt").exists()

    # re-running skips finished experiments and only adds new ones
    rows = run_sweep(["base", "no_bn"], results, ov, verbose=False)
    assert [r["name"] for r in rows] == ["no_bn"]
    assert len(pd.read_csv(results)) == 3


def test_every_experiment_builds_a_valid_model():
    from src.model import build_model
    from src.sweep import BASELINE
    import torch
    for name, changes in EXPERIMENTS.items():
        m = build_model({**BASELINE, **changes}).eval()
        assert m(torch.rand(1, 3, 128, 128)).shape == (1, 1), name
