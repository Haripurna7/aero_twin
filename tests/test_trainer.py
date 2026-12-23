
import pytest
import torch

from src.data.data_generator import generate_analytical_dataset
from src.training.trainer import train_pinn


def test_training_runs_and_returns_history():
    points, temperatures = generate_analytical_dataset(
        n_samples=40,
        seed=42,
    )

    model, history = train_pinn(
        points,
        temperatures,
        epochs=2,
        batch_size=16,
        n_pde=8,
        n_initial=8,
        n_boundary=8,
        seed=42,
        device="cpu",
    )

    assert model is not None
    assert len(history["total_loss"]) == 2
    assert len(history["data_loss"]) == 2
    assert len(history["pde_loss"]) == 2
    assert len(history["initial_loss"]) == 2
    assert len(history["boundary_loss"]) == 2
    assert len(history["validation_loss"]) == 2


def test_training_rejects_invalid_dataset_shape():
    points = torch.rand(10, 3)
    temperatures = torch.rand(10, 1)

    with pytest.raises(ValueError):
        train_pinn(points, temperatures, epochs=1)


def test_training_rejects_invalid_epoch_count():
    points, temperatures = generate_analytical_dataset(20)

    with pytest.raises(ValueError):
        train_pinn(points, temperatures, epochs=0)


def test_training_rejects_mismatched_targets():
    points, temperatures = generate_analytical_dataset(20)

    with pytest.raises(ValueError):
        train_pinn(points, temperatures[:10], epochs=1)
