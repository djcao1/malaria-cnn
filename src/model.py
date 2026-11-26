"""CNN for malaria cell classification, plus checkpoint and prediction helpers.

Input:  [B, 3, 128, 128] floats in [0, 1]  (from src.data.get_dataloaders)
Output: [B, 1] raw logits  -> use nn.BCEWithLogitsLoss for training,
                              torch.sigmoid(logit) >= 0.5 means "infected"

Interface for other scripts (evaluate.py, the notebook):
    from src.model import load_model, predict
    model = load_model("checkpoints/baseline/best.pt")
    probs, labels = predict(model, loaders["val"])   # numpy arrays, probs in [0, 1]
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

DEFAULT_CONFIG = {
    "channels": [32, 64, 128, 128],  # one conv block per entry
    "dropout": 0.3,
    "batchnorm": True,
    "hidden": 64,                     # size of the hidden fully connected layer
}


def conv_block(in_ch: int, out_ch: int, batchnorm: bool) -> nn.Sequential:
    """Conv3x3 -> (BatchNorm) -> ReLU -> MaxPool2: halves the spatial size."""
    layers = [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not batchnorm)]
    if batchnorm:
        layers.append(nn.BatchNorm2d(out_ch))
    layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
    return nn.Sequential(*layers)


class MalariaCNN(nn.Module):
    """Stack of conv blocks -> global average pool -> FC -> ReLU -> Dropout -> FC(1 logit).

    Global average pooling keeps the parameter count (and checkpoint size) small, which
    matters because the final notebook + data must fit in 5MB.
    """

    def __init__(self, channels=DEFAULT_CONFIG["channels"], dropout=DEFAULT_CONFIG["dropout"],
                 batchnorm=DEFAULT_CONFIG["batchnorm"], hidden=DEFAULT_CONFIG["hidden"]):
        super().__init__()
        if not channels:
            raise ValueError("channels must have at least one entry")
        in_chs = [3] + list(channels[:-1])
        self.features = nn.Sequential(*[conv_block(i, o, batchnorm) for i, o in zip(in_chs, channels)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[-1], hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_model(config: dict | None = None) -> MalariaCNN:
    """Build a model from a (possibly partial) config dict; missing keys use DEFAULT_CONFIG."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    return MalariaCNN(cfg["channels"], cfg["dropout"], cfg["batchnorm"], cfg["hidden"])


def model_config(config: dict | None = None) -> dict:
    """Only the keys that define the architecture (what gets stored in a checkpoint)."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    return {k: cfg[k] for k in DEFAULT_CONFIG}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def get_device(name: str = "auto") -> torch.device:
    """'auto' picks cuda (Colab) -> mps (Apple Silicon) -> cpu."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(path, model: nn.Module, config: dict, epoch: int, val_loss: float):
    """Save weights + architecture config so the model can be rebuilt without extra info."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": model_config(config),
        "epoch": epoch,
        "val_loss": val_loss,
    }, path)


def load_model(path, device="cpu") -> MalariaCNN:
    """Rebuild a model from a checkpoint written by save_checkpoint, in eval mode."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def predict(model: nn.Module, loader, device=None) -> tuple[np.ndarray, np.ndarray]:
    """Run the model over a DataLoader. Returns (probs, labels) as 1-D numpy arrays.

    probs = sigmoid(logits), in [0, 1]. Threshold at 0.5 to get 0/1 predictions.
    """
    device = device or next(model.parameters()).device
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(torch.sigmoid(model(x.to(device))).cpu())
        labels.append(y)
    return torch.cat(probs).flatten().numpy(), torch.cat(labels).flatten().numpy()
