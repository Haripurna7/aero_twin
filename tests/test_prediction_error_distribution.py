import json

import pytest
import torch

from scripts import analyze_prediction_error_distribution as distribution
from scripts import evaluate_robustness
from src.models.pinn_model import PINN


def _summary():
    return {
        "training_seeds": [42],
        "models": list(evaluate_robustness.MODEL_NAMES),
        "evaluation": {
            "samples": 4,
            "seed": 2026,
            "reference": "Analytical heat-equation solution",
        },
    }


def test_error_distribution_calculates_requested_quantiles():
    targets = torch.zeros(4, 1)
    predictions = torch.tensor([[0.0], [1.0], [2.0], [3.0]])

    metrics = distribution.calculate_error_distribution(
        predictions,
        targets,
    )

    assert metrics["median_absolute_error"] == pytest.approx(1.5)
    assert metrics["p90_absolute_error"] == pytest.approx(2.7)
    assert metrics["p95_absolute_error"] == pytest.approx(2.85)
    assert metrics["p99_absolute_error"] == pytest.approx(2.97)
    assert metrics["max_absolute_error"] == 3.0


@pytest.mark.parametrize(
    "predictions,targets,error",
    [
        ([], torch.zeros(1, 1), TypeError),
        (torch.zeros(2, 1), torch.zeros(3, 1), ValueError),
        (torch.empty(0, 1), torch.empty(0, 1), ValueError),
        (torch.tensor([[float("nan")]]), torch.zeros(1, 1), ValueError),
        (torch.zeros(1, 1), torch.tensor([[float("inf")]]), ValueError),
    ],
)
def test_error_distribution_rejects_invalid_tensors(
    predictions,
    targets,
    error,
):
    with pytest.raises(error):
        distribution.calculate_error_distribution(predictions, targets)


def test_report_generates_independent_per_seed_model_results(
    tmp_path,
    monkeypatch,
):
    checkpoint_root = tmp_path / "checkpoints"
    output_path = tmp_path / "distribution.json"

    for model_name in evaluate_robustness.MODEL_NAMES:
        model_dir = checkpoint_root / "seed_42" / model_name
        model_dir.mkdir(parents=True)
        torch.manual_seed(42)
        torch.save(
            PINN().state_dict(),
            model_dir / "pinn_model.pth",
        )

    generated = {}

    def fake_dataset(n_samples, diffusion, seed):
        generated["parameters"] = (n_samples, seed)
        return torch.zeros(n_samples, 4), torch.zeros(n_samples, 1)

    monkeypatch.setattr(
        distribution,
        "generate_analytical_dataset",
        fake_dataset,
    )

    report = distribution.generate_error_distribution_report(
        _summary(),
        checkpoint_root,
        output_path,
        device="cpu",
    )

    assert generated["parameters"] == (4, 2026)
    assert report["evaluation"]["shared_independent_test_set"] is True
    assert report["training_seeds"] == [42]
    assert set(report["per_seed_results"][0]) == {
        "seed",
        *evaluate_robustness.MODEL_NAMES,
    }
    assert output_path.is_file()
    with open(output_path, encoding="utf-8") as file:
        assert json.load(file) == report

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        distribution.generate_error_distribution_report(
            _summary(),
            checkpoint_root,
            output_path,
            device="cpu",
        )


def test_report_rejects_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model checkpoint not found"):
        distribution.generate_error_distribution_report(
            _summary(),
            tmp_path,
            tmp_path / "distribution.json",
            device="cpu",
        )


@pytest.mark.parametrize(
    "summary,error,match",
    [
        ({}, ValueError, "training_seeds"),
        (
            {
                "training_seeds": [42],
                "models": ["baseline"],
                "evaluation": {"samples": 4, "seed": 2026},
            },
            ValueError,
            "both robustness models",
        ),
        (
            {
                "training_seeds": [42],
                "models": list(evaluate_robustness.MODEL_NAMES),
                "evaluation": {"samples": 0, "seed": 2026},
            },
            ValueError,
            "positive integer",
        ),
    ],
)
def test_report_rejects_invalid_summary(summary, error, match, tmp_path):
    with pytest.raises(error, match=match):
        distribution.generate_error_distribution_report(
            summary,
            tmp_path,
            tmp_path / "distribution.json",
            device="cpu",
        )
