import json

import pytest
import torch

from scripts import evaluate_robustness
from src.data.data_generator import generate_analytical_dataset
from src.models.pinn_model import PINN
from src.training.reproducibility import deterministic_execution


def _configure_small_runner(monkeypatch, training_function):
    monkeypatch.setattr(evaluate_robustness, "DATASET_SAMPLES", 12)
    monkeypatch.setattr(evaluate_robustness, "EVALUATION_SAMPLES", 8)
    monkeypatch.setattr(evaluate_robustness, "EPOCHS", 2)
    monkeypatch.setattr(
        evaluate_robustness,
        "train_pinn",
        training_function,
    )


def test_retry_reuses_completed_run_after_interrupted_experiment(
    tmp_path,
    monkeypatch,
):
    calls = []
    should_interrupt = {"value": True}

    def train(**arguments):
        calls.append(
            (arguments["seed"], arguments["adaptive_pde_sampling"])
        )
        if arguments["adaptive_pde_sampling"] and should_interrupt["value"]:
            should_interrupt["value"] = False
            raise RuntimeError("simulated interruption")
        torch.manual_seed(arguments["seed"])
        return PINN(), {"validation_loss": [0.02, 0.01]}

    _configure_small_runner(monkeypatch, train)
    output_dir = tmp_path / "robustness"

    with pytest.raises(RuntimeError, match="simulated interruption"):
        evaluate_robustness.run_robustness_evaluation(
            seeds=(42, 7),
            output_dir=output_dir,
            device="cpu",
        )

    baseline_checkpoint = (
        output_dir / "seed_42" / "baseline" / "pinn_model.pth"
    )
    baseline_bytes = baseline_checkpoint.read_bytes()
    assert not (
        output_dir
        / "seed_42"
        / "experiment_C_adaptive"
    ).exists()
    assert not (output_dir / "robustness_summary.json").exists()

    summary = evaluate_robustness.run_robustness_evaluation(
        seeds=(42, 7),
        output_dir=output_dir,
        device="cpu",
    )

    assert len(calls) == 5
    assert baseline_checkpoint.read_bytes() == baseline_bytes
    assert summary["training_seeds"] == [42, 7]
    assert (output_dir / "robustness_summary.json").is_file()
    assert not list(output_dir.rglob(".pending-*"))


def test_partial_run_is_quarantined_then_retried_without_loss(
    tmp_path,
    monkeypatch,
):
    calls = []

    def train(**arguments):
        calls.append(arguments["adaptive_pde_sampling"])
        torch.manual_seed(arguments["seed"])
        return PINN(), {"validation_loss": [0.02, 0.01]}

    _configure_small_runner(monkeypatch, train)
    output_dir = tmp_path / "robustness"
    partial_dir = output_dir / "seed_42" / "baseline"
    partial_dir.mkdir(parents=True)
    partial_checkpoint = partial_dir / "pinn_model.pth"
    partial_checkpoint.write_bytes(b"partial")

    summary = evaluate_robustness.run_robustness_evaluation(
        seeds=(42, 7),
        output_dir=output_dir,
        device="cpu",
    )

    quarantined = list(output_dir.glob(".baseline.incomplete-*"))
    assert len(quarantined) == 0
    seed_quarantine = list(
        (output_dir / "seed_42").glob(".baseline.incomplete-*")
    )
    assert len(seed_quarantine) == 1
    assert (
        seed_quarantine[0] / "pinn_model.pth"
    ).read_bytes() == b"partial"
    assert summary["training_seeds"] == [42, 7]
    assert len(calls) == 4


def test_completed_results_are_preserved_and_not_retrained(
    tmp_path,
    monkeypatch,
):
    calls = []

    def train(**arguments):
        calls.append(arguments["seed"])
        torch.manual_seed(arguments["seed"])
        return PINN(), {"validation_loss": [0.02, 0.01]}

    _configure_small_runner(monkeypatch, train)
    output_dir = tmp_path / "robustness"
    evaluate_robustness.run_robustness_evaluation(
        seeds=(42, 7),
        output_dir=output_dir,
        device="cpu",
    )
    summary_path = output_dir / "robustness_summary.json"
    original_summary = summary_path.read_bytes()
    original_run = (
        output_dir / "seed_42" / "baseline" / "pinn_model.pth"
    ).read_bytes()

    with pytest.raises(FileExistsError, match="complete robustness summary"):
        evaluate_robustness.run_robustness_evaluation(
            seeds=(42, 7),
            output_dir=output_dir,
            device="cpu",
        )

    assert len(calls) == 4
    assert summary_path.read_bytes() == original_summary
    assert (
        output_dir / "seed_42" / "baseline" / "pinn_model.pth"
    ).read_bytes() == original_run
    assert json.loads(summary_path.read_text(encoding="utf-8"))[
        "deterministic_execution"
    ] is False


def test_deterministic_execution_option_restores_cpu_global_state():
    original = torch.are_deterministic_algorithms_enabled()

    with deterministic_execution("cpu", True):
        assert torch.are_deterministic_algorithms_enabled()

    assert torch.are_deterministic_algorithms_enabled() is original


def test_disabled_deterministic_execution_preserves_cpu_state():
    original = torch.are_deterministic_algorithms_enabled()
    points, _ = generate_analytical_dataset(3, seed=2)

    with deterministic_execution(points.device, False):
        assert torch.are_deterministic_algorithms_enabled() is original

    assert torch.are_deterministic_algorithms_enabled() is original
