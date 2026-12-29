import json

import pytest
import torch

from scripts import evaluate_robustness


def _seed_result(seed, baseline, adaptive):
    def metrics(value):
        return {
            "mae": value,
            "rmse": value + 1,
            "max_absolute_error": value + 2,
            "relative_l2_error": value + 3,
            "validation_loss": value + 4,
        }

    return {
        "seed": seed,
        "baseline": metrics(baseline),
        "experiment_C_adaptive": metrics(adaptive),
    }


@pytest.mark.parametrize(
    "seeds,error",
    [
        ("42,7", TypeError),
        ((42,), ValueError),
        ((42, 42), ValueError),
        ((42, True), TypeError),
        ((42, -7), ValueError),
        ((42, evaluate_robustness.EVALUATION_SEED), ValueError),
    ],
)
def test_seed_validation_rejects_invalid_inputs(seeds, error):
    with pytest.raises(error):
        evaluate_robustness.validate_seeds(seeds)


def test_seed_validation_preserves_requested_order():
    assert evaluate_robustness.validate_seeds((42, 2026, 7)) == (
        42,
        2026,
        7,
    )


def test_aggregation_calculates_means_and_sample_standard_deviations():
    results = [
        _seed_result(42, 1, 4),
        _seed_result(2026, 2, 5),
        _seed_result(7, 3, 6),
    ]

    aggregated = evaluate_robustness.aggregate_results(results)

    assert aggregated["baseline"]["mae"] == {
        "mean": 2.0,
        "standard_deviation": 1.0,
    }
    assert aggregated["experiment_C_adaptive"]["validation_loss"] == {
        "mean": 9.0,
        "standard_deviation": 1.0,
    }


def test_aggregation_rejects_missing_or_non_finite_metrics():
    results = [
        _seed_result(42, 1, 4),
        _seed_result(7, 2, 5),
    ]
    del results[0]["baseline"]["rmse"]

    with pytest.raises(ValueError, match="rmse"):
        evaluate_robustness.aggregate_results(results)

    results = [
        _seed_result(42, 1, 4),
        _seed_result(7, 2, 5),
    ]
    results[0]["experiment_C_adaptive"]["mae"] = float("nan")

    with pytest.raises(ValueError, match="mae"):
        evaluate_robustness.aggregate_results(results)


def test_run_generates_checkpointed_results_and_json_summary(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(evaluate_robustness, "DATASET_SAMPLES", 8)
    monkeypatch.setattr(evaluate_robustness, "EVALUATION_SAMPLES", 5)

    generated_seeds = []

    def fake_dataset(n_samples, diffusion, seed):
        generated_seeds.append(seed)
        points = torch.rand(n_samples, 4)
        targets = points[:, :1]
        return points, targets

    training_calls = []

    def fake_train(**kwargs):
        training_calls.append(kwargs)
        return (
            torch.nn.Linear(4, 1),
            {"validation_loss": [float(kwargs["seed"]) / 1000]},
        )

    monkeypatch.setattr(
        evaluate_robustness,
        "generate_analytical_dataset",
        fake_dataset,
    )
    monkeypatch.setattr(evaluate_robustness, "train_pinn", fake_train)

    output_dir = tmp_path / "robustness_evaluation"
    summary = evaluate_robustness.run_robustness_evaluation(
        seeds=(42, 7),
        output_dir=output_dir,
        device="cpu",
    )

    assert generated_seeds == [
        evaluate_robustness.EVALUATION_SEED,
        42,
        7,
    ]
    assert [call["seed"] for call in training_calls] == [42, 42, 7, 7]
    assert [call["adaptive_pde_sampling"] for call in training_calls] == [
        False,
        True,
        False,
        True,
    ]
    assert all(
        call["epochs"] == 500
        and call["learning_rate"] == 0.001
        and call["n_pde"] == 256
        and call["n_initial"] == 128
        and call["n_boundary"] == 128
        for call in training_calls
    )
    assert training_calls[1]["n_pde_candidates"] == 1024
    assert training_calls[1]["adaptive_fraction"] == 0.75
    assert summary["training_seeds"] == [42, 7]
    assert len(summary["per_seed_results"]) == 2
    assert (
        summary["aggregate_statistics"]["baseline"]["validation_loss"][
            "mean"
        ]
        == pytest.approx((0.042 + 0.007) / 2)
    )
    assert (output_dir / "seed_42" / "baseline" / "pinn_model.pth").exists()
    assert (
        output_dir
        / "seed_7"
        / "experiment_C_adaptive"
        / "training_history.pt"
    ).exists()

    summary_path = output_dir / "robustness_summary.json"
    with open(summary_path, encoding="utf-8") as file:
        saved_summary = json.load(file)
    assert saved_summary == summary

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        evaluate_robustness.run_robustness_evaluation(
            seeds=(42, 7),
            output_dir=output_dir,
            device="cpu",
        )
