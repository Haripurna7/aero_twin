import torch

from scripts import run_loss_experiments
from src.io_utils import save_torch_exclusive
from src.models.pinn_model import PINN


def test_loss_experiment_retry_after_partial_artifact_failure(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "experiments"
    monkeypatch.setattr(run_loss_experiments, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(run_loss_experiments, "EPOCHS", 1)
    monkeypatch.setattr(
        run_loss_experiments,
        "train_pinn",
        lambda **kwargs: (
            PINN(),
            {
                "total_loss": [0.1],
                "data_loss": [0.02],
                "pde_loss": [0.03],
                "initial_loss": [0.02],
                "boundary_loss": [0.02],
                "validation_loss": [0.01],
            },
        ),
    )
    monkeypatch.setattr(
        run_loss_experiments,
        "evaluate_constraints",
        lambda model, device: {},
    )
    original_save_history = run_loss_experiments.save_torch_exclusive

    def fail_history_save(data, path):
        raise OSError("simulated history-write interruption")

    monkeypatch.setattr(
        run_loss_experiments,
        "save_torch_exclusive",
        fail_history_save,
    )
    points = torch.rand(4, 4)
    temperatures = torch.rand(4, 1)

    try:
        run_loss_experiments.run_experiment(
            name="experiment_A",
            weights={"pde": 1.0, "initial": 1.0, "boundary": 1.0},
            points=points,
            temperatures=temperatures,
            evaluation_points=points,
            evaluation_targets=temperatures,
            device=torch.device("cpu"),
        )
    except OSError as error:
        assert "simulated history-write interruption" in str(error)
    else:
        raise AssertionError("Expected the simulated artifact failure.")

    experiment_dir = output_dir / "experiment_A"
    assert not experiment_dir.exists()
    assert list(output_dir.iterdir()) == []

    monkeypatch.setattr(
        run_loss_experiments,
        "save_torch_exclusive",
        original_save_history,
    )
    run_loss_experiments.run_experiment(
        name="experiment_A",
        weights={"pde": 1.0, "initial": 1.0, "boundary": 1.0},
        points=points,
        temperatures=temperatures,
        evaluation_points=points,
        evaluation_targets=temperatures,
        device=torch.device("cpu"),
    )

    assert {
        path.name for path in experiment_dir.iterdir()
    } == {
        "pinn_model.pth",
        "training_history.pt",
        "experiment_summary.json",
    }
