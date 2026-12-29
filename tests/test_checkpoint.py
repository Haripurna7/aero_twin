import pytest
import torch

from src.models.checkpoint import load_checkpoint, save_checkpoint
from src.models.pinn_model import PINN


def test_checkpoint_round_trip_on_cpu(tmp_path):
    torch.manual_seed(7)
    original = PINN(hidden_layers=(8, 8))
    path = tmp_path / "model.pth"

    save_checkpoint(original, path)
    restored = load_checkpoint(PINN(hidden_layers=(8, 8)), path, "cpu")

    for original_value, restored_value in zip(
        original.state_dict().values(),
        restored.state_dict().values(),
    ):
        assert torch.equal(original_value, restored_value)


def test_checkpoint_save_refuses_to_overwrite(tmp_path):
    path = tmp_path / "model.pth"
    model = PINN(hidden_layers=(8,))
    save_checkpoint(model, path)

    with pytest.raises(FileExistsError):
        save_checkpoint(model, path)


def test_checkpoint_load_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        load_checkpoint(PINN(), tmp_path / "missing.pth", "cpu")


def test_checkpoint_load_rejects_malformed_state_dict(tmp_path):
    path = tmp_path / "malformed.pth"
    torch.save(["not", "a", "state dictionary"], path)

    with pytest.raises(ValueError, match="state dictionary"):
        load_checkpoint(PINN(), path, "cpu")


def test_checkpoint_load_rejects_non_module():
    with pytest.raises(TypeError, match="torch.nn.Module"):
        load_checkpoint(object(), "not-used.pth", "cpu")
