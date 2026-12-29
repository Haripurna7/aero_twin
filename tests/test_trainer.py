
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


@pytest.mark.parametrize(
    "option,value,error",
    [
        ("learning_rate", float("nan"), ValueError),
        ("learning_rate", "fast", TypeError),
        ("validation_fraction", float("nan"), ValueError),
        ("validation_fraction", True, TypeError),
        ("seed", -1, ValueError),
    ],
)
def test_training_rejects_invalid_numeric_options(option, value, error):
    points, temperatures = generate_analytical_dataset(20)

    with pytest.raises(error):
        train_pinn(
            points,
            temperatures,
            epochs=1,
            **{option: value},
        )


def test_training_is_reproducible_with_same_seed():
    points, temperatures = generate_analytical_dataset(24, seed=13)
    arguments = {
        "epochs": 2,
        "batch_size": 8,
        "n_pde": 4,
        "n_initial": 4,
        "n_boundary": 4,
        "seed": 13,
        "device": "cpu",
    }

    model_a, history_a = train_pinn(points, temperatures, **arguments)
    model_b, history_b = train_pinn(points, temperatures, **arguments)

    for value_a, value_b in zip(
        model_a.state_dict().values(),
        model_b.state_dict().values(),
    ):
        assert torch.equal(value_a, value_b)
    assert history_a == history_b


def test_training_rejects_empty_dataset():
    with pytest.raises(ValueError, match="cannot be empty"):
        train_pinn(torch.empty(0, 4), torch.empty(0, 1), epochs=1)


def test_training_fails_fast_on_non_finite_loss(monkeypatch):
    points, temperatures = generate_analytical_dataset(20)

    def non_finite_loss(**kwargs):
        loss = torch.tensor(float("nan"))
        zero = torch.tensor(0.0)
        return {
            "total": loss,
            "pde": loss,
            "initial": zero,
            "boundary": zero,
        }

    monkeypatch.setattr(
        "src.training.trainer.compute_total_loss",
        non_finite_loss,
    )
    with pytest.raises(FloatingPointError, match="Non-finite total loss"):
        train_pinn(
            points,
            temperatures,
            epochs=1,
            batch_size=8,
            n_pde=4,
            n_initial=4,
            n_boundary=4,
            device="cpu",
        )
