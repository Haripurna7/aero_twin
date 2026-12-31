import json

import pytest

from scripts import analyze_robustness
from scripts import evaluate_robustness
from scripts import generate_experiment_report as experiment_report


def _robustness_summary():
    rows = []
    for seed, base_mae, adaptive_mae in (
        (42, 0.1, 0.12),
        (2026, 0.08, 0.09),
        (7, 0.11, 0.1),
    ):
        rows.append(
            {
                "seed": seed,
                "baseline": {
                    "mae": base_mae,
                    "rmse": base_mae + 0.01,
                    "max_absolute_error": base_mae + 0.2,
                    "relative_l2_error": base_mae + 0.1,
                    "validation_loss": base_mae / 10,
                },
                "experiment_C_adaptive": {
                    "mae": adaptive_mae,
                    "rmse": adaptive_mae + 0.01,
                    "max_absolute_error": adaptive_mae + 0.2,
                    "relative_l2_error": adaptive_mae + 0.1,
                    "validation_loss": adaptive_mae / 10,
                },
            }
        )
    return {
        "experiment": "multi_seed_robustness_evaluation",
        "models": list(evaluate_robustness.MODEL_NAMES),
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
            "samples": 5000,
            "seed": 314159,
            "shared_independent_test_set": True,
            "device": "cpu",
        },
        "standard_deviation": "sample (ddof=1)",
        "per_seed_results": rows,
        "aggregate_statistics": evaluate_robustness.aggregate_results(rows),
    }


def _model_comparison():
    models = []
    for name, mae in (
        ("baseline", 0.06),
        ("experiment_A", 0.08),
        ("experiment_B", 0.09),
        ("experiment_C_adaptive", 0.065),
    ):
        model = {
            "model": name,
            "epochs": 500,
            "dataset_samples": 10000,
            "training_seed": 42,
            "loss_weights": {"pde": 1.0, "initial": 1.0, "boundary": 1.0},
            "training_metrics": {"final_validation_loss": 0.01},
            "independent_prediction_metrics": {
                "mae": mae,
                "rmse": mae + 0.01,
                "max_absolute_error": mae + 0.1,
                "relative_l2_error": mae + 0.2,
            },
        }
        if name == "experiment_C_adaptive":
            model["sampling_configuration"] = {
                "n_pde_candidates": 1024,
                "adaptive_fraction": 0.75,
            }
        models.append(model)
    return {
        "project": "AeroTwin",
        "evaluation_reference": "Analytical heat-equation solution",
        "evaluation_samples": 5000,
        "evaluation_seed": 2026,
        "models": models,
    }


def _error_distribution(robustness):
    results = []
    for seed in robustness["training_seeds"]:
        result = {"seed": seed}
        for index, name in enumerate(evaluate_robustness.MODEL_NAMES):
            base = 0.05 + index * 0.01 + seed / 100000
            result[name] = {
                "median_absolute_error": base,
                "p90_absolute_error": base + 0.01,
                "p95_absolute_error": base + 0.02,
                "p99_absolute_error": base + 0.03,
                "max_absolute_error": base + 0.04,
            }
        results.append(result)
    return {
        "analysis": "absolute_prediction_error_distribution",
        "reference": "Analytical heat-equation solution",
        "evaluation": {
            "samples": robustness["evaluation"]["samples"],
            "seed": robustness["evaluation"]["seed"],
            "shared_independent_test_set": True,
            "device": "cpu",
        },
        "training_seeds": robustness["training_seeds"],
        "models": list(evaluate_robustness.MODEL_NAMES),
        "metrics": list(
            experiment_report.DISTRIBUTION_METRICS
        ),
        "per_seed_results": results,
    }


def test_report_combines_inputs_and_selects_lowest_measured_mae():
    robustness = _robustness_summary()
    distribution = _error_distribution(robustness)

    report = experiment_report.build_experiment_report(
        _model_comparison(),
        robustness,
        distribution,
    )

    assert report["best_performing_configuration"]["model"] == "baseline"
    assert (
        report["best_performing_configuration"]["measured_mae"] == 0.06
    )
    assert len(report["model_comparison"]["models"]) == 4
    assert report["robustness"]["statistics"] == (
        analyze_robustness.calculate_advanced_statistics(
            robustness["per_seed_results"]
        )
    )
    assert len(report["prediction_error_distribution"]["per_seed_results"]) == 3
    assert report["limitations"]
    assert report["experiment_configuration"]["robustness_training"] == (
        robustness["training_configuration"]
    )


def test_report_describes_equal_robustness_means_as_a_tie():
    robustness = _robustness_summary()
    for result in robustness["per_seed_results"]:
        result["experiment_C_adaptive"]["mae"] = result["baseline"]["mae"]
    robustness["aggregate_statistics"] = evaluate_robustness.aggregate_results(
        robustness["per_seed_results"]
    )
    distribution = _error_distribution(robustness)

    report = experiment_report.build_experiment_report(
        _model_comparison(),
        robustness,
        distribution,
    )

    assert "had equal mean MAE" in report["findings"][1]
    assert "had the lower mean MAE" not in report["findings"][1]


def test_report_generation_reads_files_and_refuses_overwrite(tmp_path):
    robustness = _robustness_summary()
    distribution = _error_distribution(robustness)
    sources = {
        "comparison.json": _model_comparison(),
        "robustness.json": robustness,
        "distribution.json": distribution,
    }
    for name, contents in sources.items():
        (tmp_path / name).write_text(
            json.dumps(contents),
            encoding="utf-8",
        )

    output_path = tmp_path / "report.json"
    report = experiment_report.generate_experiment_report(
        tmp_path / "comparison.json",
        tmp_path / "robustness.json",
        tmp_path / "distribution.json",
        output_path,
    )
    assert output_path.is_file()
    assert json.loads(output_path.read_text(encoding="utf-8")) == report
    assert report["source_files"] == {
        "model_comparison": "comparison.json",
        "robustness": "robustness.json",
        "prediction_error_distribution": "distribution.json",
    }

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        experiment_report.generate_experiment_report(
            tmp_path / "comparison.json",
            tmp_path / "robustness.json",
            tmp_path / "distribution.json",
            output_path,
        )


def test_report_generation_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError, match="Required report input"):
        experiment_report.generate_experiment_report(
            tmp_path / "missing.json",
            tmp_path / "also_missing.json",
            tmp_path / "other_missing.json",
            tmp_path / "report.json",
        )


@pytest.mark.parametrize(
    "mutate,error,match",
    [
        (
            lambda comparison, robustness, distribution: comparison[
                "models"
            ][0]["independent_prediction_metrics"].update(mae=float("nan")),
            ValueError,
            "finite number",
        ),
        (
            lambda comparison, robustness, distribution: distribution[
                "per_seed_results"
            ].pop(),
            ValueError,
            "per-seed results are incomplete",
        ),
        (
            lambda comparison, robustness, distribution: distribution[
                "per_seed_results"
            ][0]["baseline"].update(p90_absolute_error=float("inf")),
            ValueError,
            "finite number",
        ),
        (
            lambda comparison, robustness, distribution: robustness[
                "training_seeds"
            ].pop(),
            ValueError,
            "missing or unexpected seeds",
        ),
    ],
)
def test_report_rejects_missing_or_invalid_metrics(
    mutate,
    error,
    match,
):
    comparison = _model_comparison()
    robustness = _robustness_summary()
    distribution = _error_distribution(robustness)
    mutate(comparison, robustness, distribution)

    with pytest.raises(error, match=match):
        experiment_report.build_experiment_report(
            comparison,
            robustness,
            distribution,
        )
