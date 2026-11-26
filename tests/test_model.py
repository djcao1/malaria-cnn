import numpy as np
import torch
from torch import nn

from src.data import get_dataloaders
from src.model import build_model, count_params, load_model, predict, save_checkpoint


def test_output_is_one_logit_per_image():
    model = build_model().eval()
    assert model(torch.rand(4, 3, 128, 128)).shape == (4, 1)


def test_default_model_is_small_enough_for_5mb_budget():
    # float32 = 4 bytes/param; keep the checkpoint well under 2MB
    assert count_params(build_model()) * 4 < 2_000_000


def test_config_changes_architecture():
    small = build_model({"channels": [16, 32, 64], "batchnorm": False})
    assert count_params(small) < count_params(build_model())
    assert not any(isinstance(m, nn.BatchNorm2d) for m in small.modules())
    assert small.eval()(torch.rand(2, 3, 128, 128)).shape == (2, 1)


def test_checkpoint_round_trip(tmp_path):
    cfg = {"channels": [8, 16], "dropout": 0.1}
    model = build_model(cfg).eval()
    path = tmp_path / "ckpt" / "best.pt"
    save_checkpoint(path, model, cfg, epoch=3, val_loss=0.25)
    loaded = load_model(path)
    x = torch.rand(2, 3, 128, 128)
    assert torch.allclose(model(x), loaded(x))
    assert not loaded.training


def test_can_overfit_one_batch():
    torch.manual_seed(0)
    model = build_model({"dropout": 0.0})
    x, y = torch.rand(8, 3, 64, 64), torch.tensor([[0.], [1.]] * 4)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(60):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.05


def test_predict_returns_probabilities(synthetic_data):
    csv, data_dir = synthetic_data
    loader = get_dataloaders(csv, data_dir, batch_size=8, num_workers=0)["val"]
    probs, labels = predict(build_model(), loader)
    assert probs.shape == labels.shape == (len(loader.dataset),)
    assert np.all((probs >= 0) & (probs <= 1))
    assert set(np.unique(labels)) <= {0.0, 1.0}
