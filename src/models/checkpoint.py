from collections.abc import Mapping
from pathlib import Path

import torch

from src.io_utils import save_torch_exclusive


def save_checkpoint(model, path):
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    return save_torch_exclusive(model.state_dict(), path)


def load_checkpoint(model, path, device=None):
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    if device is None:
        device = next(model.parameters(), torch.empty(0)).device
    else:
        device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported checkpoint device: {device.type}")

    model = model.to(device)
    state_dict = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"Checkpoint must contain a state dictionary: {path}")
    model.load_state_dict(state_dict)
    return model
