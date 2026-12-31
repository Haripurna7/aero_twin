import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_prediction_error_distribution import (
    DISTRIBUTION_METRICS,
)
from scripts.analyze_robustness import (
    calculate_advanced_statistics,
    validate_robustness_summary,
)
from scripts.evaluate_robustness import MODEL_NAMES


MODEL_COMPARISON_PATH = ROOT / "results" / "evaluations" / "model_comparison.json"
ROBUSTNESS_PATH = (
    ROOT / "results" / "robustness_evaluation" / "robustness_summary.json"
)
ERROR_DISTRIBUTION_PATH = (
    ROOT / "results" / "prediction_error_distribution.json"
)
OUTPUT_PATH = ROOT / "results" / "generated_reports" / "experiment_report.json"
PREDICTION_METRICS = (
    "mae",
    "rmse",
    "max_absolute_error",
    "relative_l2_error",
)


def _reject_json_constant(value):
    raise ValueError(f"Non-finite JSON value is not allowed: {value}")


def _read_json(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required report input not found: {path}")
    with open(path, "r", encoding="utf-8") as file:
        value = json.load(file, parse_constant=_reject_json_constant)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _number(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _validate_model_comparison(data):
    if not isinstance(data, dict):
        raise TypeError("model_comparison must be a dictionary.")
    if data.get("project") != "AeroTwin":
        raise ValueError("Unexpected project in model comparison.")
    n_samples = data.get("evaluation_samples")
    evaluation_seed = data.get("evaluation_seed")
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples <= 0:
        raise ValueError("Model comparison evaluation_samples must be positive.")
    if isinstance(evaluation_seed, bool) or not isinstance(evaluation_seed, int):
        raise ValueError("Model comparison evaluation_seed must be an integer.")

    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("Model comparison must include model results.")
    names = []
    for model in models:
        if not isinstance(model, dict):
            raise TypeError("Each model comparison record must be an object.")
        name = model.get("model")
        if not isinstance(name, str) or not name:
            raise ValueError("Each model comparison record needs a model name.")
        if name in names:
            raise ValueError(f"Duplicate model comparison result: {name}.")
        names.append(name)

        metrics = model.get("independent_prediction_metrics")
        if not isinstance(metrics, dict):
            raise ValueError(f"Missing independent metrics for {name}.")
        for metric in PREDICTION_METRICS:
            _number(metrics.get(metric), f"{name}.{metric}")

        training_metrics = model.get("training_metrics")
        if not isinstance(training_metrics, dict):
            raise ValueError(f"Missing training metrics for {name}.")
        _number(
            training_metrics.get("final_validation_loss"),
            f"{name}.final_validation_loss",
        )

        for field in ("epochs", "dataset_samples", "training_seed"):
            field_value = model.get(field)
            if (
                isinstance(field_value, bool)
                or not isinstance(field_value, int)
                or field_value <= 0
            ):
                raise ValueError(f"{name}.{field} must be a positive integer.")
        loss_weights = model.get("loss_weights")
        if not isinstance(loss_weights, dict) or not loss_weights:
            raise ValueError(f"Missing loss weights for {name}.")
        for weight_name, weight_value in loss_weights.items():
            _number(weight_value, f"{name}.loss_weights.{weight_name}")

        sampling_configuration = model.get("sampling_configuration")
        if sampling_configuration is not None:
            if not isinstance(sampling_configuration, dict):
                raise ValueError(
                    f"Sampling configuration for {name} must be an object."
                )
            for setting_name, setting_value in sampling_configuration.items():
                _number(
                    setting_value,
                    f"{name}.sampling_configuration.{setting_name}",
                )

    return models


def _validate_error_distribution(data, robustness_summary):
    if not isinstance(data, dict):
        raise TypeError("error_distribution must be a dictionary.")
    if data.get("analysis") != "absolute_prediction_error_distribution":
        raise ValueError("Unexpected error distribution analysis identifier.")
    if data.get("reference") != robustness_summary["evaluation"]["reference"]:
        raise ValueError("Error distribution reference does not match robustness.")
    if data.get("models") != list(MODEL_NAMES):
        raise ValueError("Error distribution must include both robustness models.")
    if data.get("training_seeds") != robustness_summary["training_seeds"]:
        raise ValueError("Error distribution seeds do not match robustness data.")

    evaluation = data.get("evaluation")
    robust_evaluation = robustness_summary["evaluation"]
    if (
        not isinstance(evaluation, dict)
        or evaluation.get("samples") != robust_evaluation["samples"]
        or evaluation.get("seed") != robust_evaluation["seed"]
        or evaluation.get("shared_independent_test_set") is not True
    ):
        raise ValueError("Error distribution evaluation metadata is inconsistent.")
    if data.get("metrics") != list(DISTRIBUTION_METRICS):
        raise ValueError("Error distribution metrics are incomplete.")

    results = data.get("per_seed_results")
    if not isinstance(results, list) or len(results) != len(
        robustness_summary["training_seeds"]
    ):
        raise ValueError("Error distribution per-seed results are incomplete.")
    if [result.get("seed") for result in results if isinstance(result, dict)] != (
        robustness_summary["training_seeds"]
    ):
        raise ValueError("Error distribution seed order is inconsistent.")
    for result in results:
        if set(result) != {"seed", *MODEL_NAMES}:
            raise ValueError(
                f"Seed {result['seed']} must contain both model distributions."
            )
        for model_name in MODEL_NAMES:
            metrics = result[model_name]
            if not isinstance(metrics, dict) or set(metrics) != set(
                DISTRIBUTION_METRICS
            ):
                raise ValueError(
                    f"Distribution metrics for seed {result['seed']}, "
                    f"{model_name} are incomplete."
                )
            for metric in DISTRIBUTION_METRICS:
                value = _number(
                    metrics[metric],
                    f"seed {result['seed']}.{model_name}.{metric}",
                )
                if value < 0:
                    raise ValueError(
                        f"seed {result['seed']}.{model_name}.{metric} "
                        "cannot be negative."
                    )
            values = [metrics[metric] for metric in DISTRIBUTION_METRICS]
            if values != sorted(values):
                raise ValueError(
                    f"Distribution quantiles are not ordered for "
                    f"seed {result['seed']}, {model_name}."
                )

    return results


def build_experiment_report(
    model_comparison,
    robustness_summary,
    error_distribution,
    source_files=None,
):
    comparison_models = _validate_model_comparison(model_comparison)
    validate_robustness_summary(robustness_summary)
    distribution_results = _validate_error_distribution(
        error_distribution,
        robustness_summary,
    )

    best_model = min(
        comparison_models,
        key=lambda model: model["independent_prediction_metrics"]["mae"],
    )
    advanced_statistics = calculate_advanced_statistics(
        robustness_summary["per_seed_results"]
    )
    baseline_mae = advanced_statistics["baseline"]["mae"]["mean"]
    adaptive_mae = advanced_statistics["experiment_C_adaptive"]["mae"]["mean"]
    if baseline_mae < adaptive_mae:
        robustness_finding = (
            f"Across the recorded robustness seeds, baseline had the lower "
            f"mean MAE ({baseline_mae:.8g} versus {adaptive_mae:.8g})."
        )
    elif adaptive_mae < baseline_mae:
        robustness_finding = (
            f"Across the recorded robustness seeds, experiment_C_adaptive "
            f"had the lower mean MAE "
            f"({adaptive_mae:.8g} versus {baseline_mae:.8g})."
        )
    else:
        robustness_finding = (
            f"Across the recorded robustness seeds, baseline and "
            f"experiment_C_adaptive had equal mean MAE "
            f"({baseline_mae:.8g})."
        )

    comparison_summary = []
    for model in comparison_models:
        comparison_summary.append(
            {
                "model": model["model"],
                "epochs": model["epochs"],
                "dataset_samples": model["dataset_samples"],
                "training_seed": model["training_seed"],
                "loss_weights": model["loss_weights"],
                "sampling_configuration": model.get(
                    "sampling_configuration"
                ),
                "independent_prediction_metrics": model[
                    "independent_prediction_metrics"
                ],
                "final_validation_loss": model["training_metrics"][
                    "final_validation_loss"
                ],
            }
        )

    best_configuration = {
        "model": best_model["model"],
        "selection_metric": "independent_prediction_metrics.mae",
        "selection_rule": "lowest measured MAE; lower is better",
        "measured_mae": best_model["independent_prediction_metrics"]["mae"],
        "epochs": best_model["epochs"],
        "dataset_samples": best_model["dataset_samples"],
        "training_seed": best_model["training_seed"],
        "loss_weights": best_model["loss_weights"],
        "sampling_configuration": best_model.get("sampling_configuration"),
    }

    findings = [
        (
            f"The model comparison's lowest single-run independent MAE was "
            f"{best_configuration['measured_mae']:.8g} for "
            f"{best_configuration['model']}."
        ),
        robustness_finding,
    ]

    if source_files is None:
        source_files = {
            "model_comparison": "results/evaluations/model_comparison.json",
            "robustness": "results/robustness_evaluation/robustness_summary.json",
            "prediction_error_distribution": (
                "results/prediction_error_distribution.json"
            ),
        }
    expected_source_keys = {
        "model_comparison",
        "robustness",
        "prediction_error_distribution",
    }
    if (
        not isinstance(source_files, dict)
        or set(source_files) != expected_source_keys
        or any(
            not isinstance(path, str) or not path
            for path in source_files.values()
        )
    ):
        raise ValueError("Report source_files must contain valid source paths.")

    return {
        "report": "AeroTwin PINN experiment report",
        "source_files": source_files,
        "model_comparison": {
            "evaluation_reference": model_comparison.get(
                "evaluation_reference"
            ),
            "evaluation_samples": model_comparison["evaluation_samples"],
            "evaluation_seed": model_comparison["evaluation_seed"],
            "models": comparison_summary,
        },
        "robustness": {
            "training_seeds": robustness_summary["training_seeds"],
            "configuration": robustness_summary["training_configuration"],
            "statistics": advanced_statistics,
        },
        "prediction_error_distribution": {
            "evaluation": error_distribution["evaluation"],
            "metrics": list(DISTRIBUTION_METRICS),
            "per_seed_results": distribution_results,
        },
        "best_performing_configuration": best_configuration,
        "findings": findings,
        "limitations": [
            "Robustness statistics are based on three training seeds.",
            (
                "The additional model comparison includes single-run results; "
                "it is not a multi-seed comparison for every configured model."
            ),
            (
                "Prediction error distributions use the shared independent "
                "analytical test sample and do not establish performance on "
                "other data distributions."
            ),
            (
                "The best-performing configuration is selected by one "
                "predefined metric and is not a statistical significance claim."
            ),
        ],
        "experiment_configuration": {
            "robustness_training": robustness_summary[
                "training_configuration"
            ],
            "robustness_evaluation": robustness_summary["evaluation"],
            "model_comparison_evaluation": {
                "samples": model_comparison["evaluation_samples"],
                "seed": model_comparison["evaluation_seed"],
                "reference": model_comparison.get("evaluation_reference"),
            },
        },
    }


def generate_experiment_report(
    model_comparison_path=MODEL_COMPARISON_PATH,
    robustness_path=ROBUSTNESS_PATH,
    error_distribution_path=ERROR_DISTRIBUTION_PATH,
    output_path=OUTPUT_PATH,
    source_files=None,
):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing experiment report: {output_path}"
        )

    if source_files is None:
        source_paths = {
            "model_comparison": model_comparison_path,
            "robustness": robustness_path,
            "prediction_error_distribution": error_distribution_path,
        }
        source_files = {}
        for key, source_path in source_paths.items():
            resolved_path = Path(source_path).resolve()
            try:
                source_files[key] = resolved_path.relative_to(ROOT).as_posix()
            except ValueError:
                source_files[key] = resolved_path.name

    report = build_experiment_report(
        _read_json(model_comparison_path),
        _read_json(robustness_path),
        _read_json(error_distribution_path),
        source_files=source_files,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "x", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)
    return report


def main():
    report = generate_experiment_report(
        model_comparison_path=MODEL_COMPARISON_PATH,
        robustness_path=ROBUSTNESS_PATH,
        error_distribution_path=ERROR_DISTRIBUTION_PATH,
        output_path=OUTPUT_PATH,
    )
    print(json.dumps(report, indent=4, allow_nan=False))
    print("Saved experiment report:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
