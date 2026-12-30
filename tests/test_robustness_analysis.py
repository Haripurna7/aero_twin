import json
import pytest
import torch

from scripts import analyze_robustness
from scripts import evaluate_robustness
from src.data.data_generator import generate_analytical_dataset
from src.evaluation.metrics import calculate_metrics
from src.models.pinn_model import PINN
from src.physics.heat_equation import HeatEquation


def _metrics(value):
    return {
        "mae": value,
        "rmse": value + 1,
        "max_absolute_error": value + 2,
        "relative_l2_error": value + 3,
        "validation_loss": value + 4,
    }


def _valid_summary():
    per_seed = []
    for seed, baseline, adaptive in ((42, 1, 4), (2026, 2, 5), (7, 3, 6)):
        per_seed.append(
            {
                "seed": seed,
                "baseline": _metrics(baseline),
                "experiment_C_adaptive": _metrics(adaptive),
            }
        )
    return {
        "experiment": "multi_seed_robustness_evaluation",
        "models": ["baseline", "experiment_C_adaptive"],
        "training_seeds": [42, 2026, 7],
        "training_configuration": {
            "epochs": 500,
            "learning_rate": 0.001,
            "batch_size": 256,
            "n_pde": 256,
            "n_initial": 128,
            "n_boundary": 128,
            "dataset_samples": 10000,
            "validation_fraction": 0.2,
            "experiment_C": {
                "n_pde_candidates": 1024,
                "adaptive_fraction": 0.75,
            },
        },
        "evaluation": {
            "reference": "Analytical heat-equation solution",
            "samples": evaluate_robustness.EVALUATION_SAMPLES,
            "seed": evaluate_robustness.EVALUATION_SEED,
            "shared_independent_test_set": True,
        },
        "standard_deviation": "sample (ddof=1)",
        "per_seed_results": per_seed,
        "aggregate_statistics": evaluate_robustness.aggregate_results(
            per_seed
        ),
    }


def _valid_run_summaries(summary):
    runs = []
    for result in summary["per_seed_results"]:
        for model_name in evaluate_robustness.MODEL_NAMES:
            adaptive = model_name == "experiment_C_adaptive"
            runs.append(
                {
                    "seed": result["seed"],
                    "model": model_name,
                    "epochs": 500,
                    "metrics": dict(result[model_name]),
                    "adaptive_pde_sampling": adaptive,
                    "n_pde_candidates": 1024 if adaptive else None,
                    "adaptive_fraction": 0.75 if adaptive else None,
                }
            )
    return runs


def test_summary_validation_recomputes_aggregates_and_checks_run_files():
    summary = _valid_summary()

    aggregates = analyze_robustness.validate_robustness_summary(
        summary,
        _valid_run_summaries(summary),
    )

    assert aggregates == summary["aggregate_statistics"]


def test_advanced_statistics_calculate_summary_and_coefficient_of_variation():
    summary = _valid_summary()

    statistics_by_model = analyze_robustness.calculate_advanced_statistics(
        summary["per_seed_results"]
    )

    assert statistics_by_model["baseline"]["mae"] == {
        "mean": 2.0,
        "standard_deviation": 1.0,
        "median": 2.0,
        "minimum": 1.0,
        "maximum": 3.0,
        "coefficient_of_variation": 0.5,
    }


def test_advanced_statistics_mark_zero_mean_coefficient_as_undefined():
    summary = _valid_summary()
    for result in summary["per_seed_results"]:
        result["baseline"]["mae"] = 0.0

    statistics_by_model = analyze_robustness.calculate_advanced_statistics(
        summary["per_seed_results"]
    )

    assert statistics_by_model["baseline"]["mae"] == {
        "mean": 0.0,
        "standard_deviation": 0.0,
        "median": 0.0,
        "minimum": 0.0,
        "maximum": 0.0,
        "coefficient_of_variation": None,
    }


@pytest.mark.parametrize(
    "rows,error,match",
    [
        ([], ValueError, "At least two"),
        ([{}], ValueError, "At least two"),
        ("not-a-sequence", TypeError, "list or tuple"),
    ],
)
def test_advanced_statistics_reject_invalid_sample_collections(
    rows,
    error,
    match,
):
    with pytest.raises(error, match=match):
        analyze_robustness.calculate_advanced_statistics(rows)


def test_advanced_statistics_reject_missing_and_non_finite_values():
    summary = _valid_summary()
    summary["per_seed_results"][0]["baseline"].pop("mae")

    with pytest.raises(ValueError, match="exactly these metrics"):
        analyze_robustness.calculate_advanced_statistics(
            summary["per_seed_results"]
        )

    summary = _valid_summary()
    summary["per_seed_results"][0]["experiment_C_adaptive"]["rmse"] = float(
        "inf"
    )
    with pytest.raises(ValueError, match="finite number"):
        analyze_robustness.calculate_advanced_statistics(
            summary["per_seed_results"]
        )


@pytest.mark.parametrize(
    "mutation,error,match",
    [
        (
            lambda summary: summary["per_seed_results"][0]["baseline"].pop(
                "rmse"
            ),
            ValueError,
            "exactly these metrics",
        ),
        (
            lambda summary: summary["per_seed_results"][0]["baseline"].update(
                mae=float("nan")
            ),
            ValueError,
            "finite number",
        ),
        (
            lambda summary: summary["per_seed_results"].pop(),
            ValueError,
            "every required training seed",
        ),
        (
            lambda summary: summary["aggregate_statistics"]["baseline"][
                "mae"
            ].update(mean=99),
            ValueError,
            "Aggregate mean mismatch",
        ),
    ],
)
def test_summary_validation_rejects_bad_records(mutation, error, match):
    summary = _valid_summary()
    mutation(summary)

    with pytest.raises(error, match=match):
        analyze_robustness.validate_robustness_summary(summary)


@pytest.mark.parametrize(
    "metric",
    evaluate_robustness.METRICS,
)
def test_summary_validation_rejects_negative_metrics(metric):
    summary = _valid_summary()
    summary["per_seed_results"][0]["baseline"][metric] = -0.1
    summary["aggregate_statistics"] = evaluate_robustness.aggregate_results(
        summary["per_seed_results"]
    )

    with pytest.raises(ValueError, match="cannot be negative"):
        analyze_robustness.validate_robustness_summary(summary)


def test_run_summary_validation_rejects_metric_mismatch():
    summary = _valid_summary()
    run_summaries = _valid_run_summaries(summary)
    run_summaries[0]["metrics"]["mae"] = 20

    with pytest.raises(ValueError, match="Run metric mismatch"):
        analyze_robustness.validate_robustness_summary(
            summary,
            run_summaries,
        )


def test_json_reader_rejects_non_finite_constants(tmp_path):
    path = tmp_path / "non_finite.json"
    path.write_text('{"metric": NaN}', encoding="utf-8")

    with pytest.raises(ValueError, match="Non-finite JSON"):
        analyze_robustness._read_json(path)


def test_checkpoint_and_history_metrics_are_recomputed(tmp_path, monkeypatch):
    monkeypatch.setattr(analyze_robustness, "EVALUATION_SAMPLES", 5)
    summary = _valid_summary()
    summary["evaluation"]["samples"] = 5

    physics = HeatEquation()
    points, targets = generate_analytical_dataset(
        5,
        diffusion=physics.diffusion,
        seed=analyze_robustness.EVALUATION_SEED,
    )
    summary["per_seed_results"] = []

    for seed in analyze_robustness.RUN_SEEDS:
        seed_result = {"seed": seed}
        for model_name in analyze_robustness.MODEL_NAMES:
            model_dir = tmp_path / f"seed_{seed}" / model_name
            model_dir.mkdir(parents=True)

            torch.manual_seed(seed)
            model = PINN()
            with torch.no_grad():
                prediction = model(points)
            metrics = calculate_metrics(prediction, targets)
            validation_loss = seed / 1000
            metrics["validation_loss"] = validation_loss
            seed_result[model_name] = metrics

            torch.save(model.state_dict(), model_dir / "pinn_model.pth")
            torch.save(
                {"validation_loss": [validation_loss]},
                model_dir / "training_history.pt",
            )
            with open(
                model_dir / "run_summary.json",
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    {
                        "seed": seed,
                        "model": model_name,
                        "epochs": 500,
                        "metrics": metrics,
                        "adaptive_pde_sampling": (
                            model_name == "experiment_C_adaptive"
                        ),
                        "n_pde_candidates": (
                            1024
                            if model_name == "experiment_C_adaptive"
                            else None
                        ),
                        "adaptive_fraction": (
                            0.75
                            if model_name == "experiment_C_adaptive"
                            else None
                        ),
                    },
                    file,
                )

        summary["per_seed_results"].append(seed_result)

    summary["aggregate_statistics"] = evaluate_robustness.aggregate_results(
        summary["per_seed_results"]
    )
    with open(
        tmp_path / "robustness_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file)

    loaded_summary, _ = analyze_robustness.validate_robustness_outputs(tmp_path)

    assert loaded_summary["training_seeds"] == [42, 2026, 7]


def test_comparison_plots_generate_three_files_without_overwriting(
    tmp_path,
):
    summary = _valid_summary()
    output_dir = tmp_path / "plots"

    paths = analyze_robustness.create_comparison_plots(
        summary,
        output_dir=output_dir,
    )

    assert {path.name for path in paths} == {
        "mae_by_seed.png",
        "rmse_by_seed.png",
        "validation_loss_by_seed.png",
    }
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        analyze_robustness.create_comparison_plots(
            summary,
            output_dir=output_dir,
        )
