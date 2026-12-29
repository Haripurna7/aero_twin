import json

import torch

from scripts import compare_models
from scripts import plot_training_history
from scripts import train_baseline
from src.data.data_generator import generate_analytical_dataset
from src.models.pinn_model import PINN
from src.training.trainer import train_pinn


def test_fresh_baseline_summary_is_read_by_consumers(tmp_path, monkeypatch):
    output_dir = tmp_path / "models" / "baseline"
    dataset_path = tmp_path / "thermal_dataset.pt"
    torch.save(
        {
            "points": torch.rand(4, 4),
            "temperatures": torch.rand(4, 1),
        },
        dataset_path,
    )
    history = {
        "total_loss": [0.5],
        "data_loss": [0.1],
        "validation_loss": [0.2],
        "pde_loss": [0.1],
        "initial_loss": [0.1],
        "boundary_loss": [0.1],
    }

    monkeypatch.setattr(train_baseline, "DATASET_PATH", dataset_path)
    monkeypatch.setattr(train_baseline, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(
        train_baseline,
        "train_pinn",
        lambda **kwargs: (PINN(hidden_layers=(4,)), history),
    )

    train_baseline.main()

    summary_path = output_dir / "training_summary.json"
    assert summary_path.is_file()
    with summary_path.open(encoding="utf-8") as file:
        summary = json.load(file)
    assert summary["optimization_steps"] == 1
    assert summary["updates_per_epoch"] == 1
    assert "not a full pass" in summary["training_step_semantics"]

    assert compare_models.MODEL_CONFIGS["baseline"]["summary_path"] == (
        compare_models.MODELS_DIR / "baseline" / "training_summary.json"
    )
    monkeypatch.setitem(
        compare_models.MODEL_CONFIGS["baseline"],
        "summary_path",
        summary_path,
    )
    assert compare_models.load_json(
        compare_models.MODEL_CONFIGS["baseline"]["summary_path"]
    ) == summary

    monkeypatch.setattr(
        plot_training_history,
        "HISTORY_PATH",
        output_dir / "training_history.pt",
    )
    monkeypatch.setattr(
        plot_training_history,
        "SUMMARY_PATH",
        summary_path,
    )
    monkeypatch.setattr(
        plot_training_history,
        "OUTPUT_DIR",
        tmp_path / "plots",
    )
    plot_training_history.main()


def test_training_logs_optimizer_updates_not_dataset_epochs(capsys):
    points, temperatures = generate_analytical_dataset(8, seed=3)
    _, history = train_pinn(
        points,
        temperatures,
        epochs=2,
        batch_size=4,
        n_pde=2,
        n_initial=2,
        n_boundary=2,
        device="cpu",
        seed=3,
    )

    assert len(history["total_loss"]) == 2
    assert "Optimizer update [1/2]" in capsys.readouterr().out
