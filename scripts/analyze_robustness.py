import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_robustness import (
    BATCH_SIZE,
    DATASET_SAMPLES,
    EPOCHS,
    EVALUATION_SAMPLES,
    EVALUATION_SEED,
    LEARNING_RATE,
    METRICS,
    MODEL_NAMES,
    N_BOUNDARY,
    N_INITIAL,
    N_PDE,
    RUN_SEEDS,
    aggregate_results,
)
from src.data.data_generator import generate_analytical_dataset
from src.evaluation.metrics import calculate_metrics
from src.models.pinn_model import PINN
from src.physics.heat_equation import HeatEquation


INPUT_DIR = ROOT / "results" / "robustness_evaluation"
OUTPUT_DIR = ROOT / "results" / "robustness_analysis"
PLOT_METRICS = {
    "mae": ("mae_by_seed.png", "MAE", "Independent Test MAE by Training Seed"),
    "rmse": (
        "rmse_by_seed.png",
        "RMSE",
        "Independent Test RMSE by Training Seed",
    ),
    "validation_loss": (
        "validation_loss_by_seed.png",
        "Validation loss",
        "Validation Loss by Training Seed",
    ),
}


def _reject_json_constant(value):
    raise ValueError(f"Non-finite JSON value is not allowed: {value}")


def _read_json(path):
    with open(path, "r", encoding="utf-8") as file:
        result = json.load(file, parse_constant=_reject_json_constant)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return result


def _finite_number(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _validate_metrics(metrics, context):
    if not isinstance(metrics, dict) or set(metrics) != set(METRICS):
        raise ValueError(
            f"{context} must contain exactly these metrics: "
            f"{', '.join(METRICS)}."
        )
    for metric in METRICS:
        _finite_number(metrics[metric], f"{context}.{metric}")


def validate_robustness_summary(summary, run_summaries=None):
    if not isinstance(summary, dict):
        raise TypeError("summary must be a dictionary.")

    if summary.get("experiment") != "multi_seed_robustness_evaluation":
        raise ValueError("Unexpected robustness experiment identifier.")
    if summary.get("models") != list(MODEL_NAMES):
        raise ValueError("Robustness summary must contain exactly both models.")
    if summary.get("training_seeds") != list(RUN_SEEDS):
        raise ValueError("Robustness summary has missing or unexpected seeds.")
    if summary.get("standard_deviation") != "sample (ddof=1)":
        raise ValueError("Unexpected standard-deviation convention.")

    configuration = summary.get("training_configuration")
    expected_configuration = {
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "n_pde": N_PDE,
        "n_initial": N_INITIAL,
        "n_boundary": N_BOUNDARY,
        "dataset_samples": DATASET_SAMPLES,
        "validation_fraction": 0.2,
    }
    if not isinstance(configuration, dict) or any(
        configuration.get(key) != value
        for key, value in expected_configuration.items()
    ):
        raise ValueError("Training configuration does not match the experiment.")
    adaptive_configuration = configuration.get("experiment_C")
    if adaptive_configuration != {
        "n_pde_candidates": 1024,
        "adaptive_fraction": 0.75,
    }:
        raise ValueError("Experiment C sampling configuration is incorrect.")

    evaluation = summary.get("evaluation")
    if not isinstance(evaluation, dict):
        raise ValueError("Robustness summary is missing evaluation metadata.")
    if (
        evaluation.get("samples") != EVALUATION_SAMPLES
        or evaluation.get("seed") != EVALUATION_SEED
        or evaluation.get("shared_independent_test_set") is not True
        or evaluation.get("reference") != "Analytical heat-equation solution"
    ):
        raise ValueError("Evaluation metadata does not match the test procedure.")

    per_seed = summary.get("per_seed_results")
    if not isinstance(per_seed, list) or len(per_seed) != len(RUN_SEEDS):
        raise ValueError("Expected one result for every required training seed.")

    if [result.get("seed") for result in per_seed if isinstance(result, dict)] != list(
        RUN_SEEDS
    ):
        raise ValueError("Per-seed results are incomplete or out of order.")

    for result in per_seed:
        if set(result) != {"seed", *MODEL_NAMES}:
            raise ValueError(
                f"Seed {result['seed']} must contain exactly both model results."
            )
        for model_name in MODEL_NAMES:
            _validate_metrics(
                result[model_name],
                f"seed {result['seed']}.{model_name}",
            )

    expected_aggregates = aggregate_results(per_seed)
    actual_aggregates = summary.get("aggregate_statistics")
    if not isinstance(actual_aggregates, dict) or set(actual_aggregates) != set(
        MODEL_NAMES
    ):
        raise ValueError("Aggregate statistics are missing or unexpected.")

    for model_name in MODEL_NAMES:
        model_aggregates = actual_aggregates[model_name]
        if not isinstance(model_aggregates, dict) or set(model_aggregates) != set(
            METRICS
        ):
            raise ValueError(
                f"Aggregate metrics for {model_name} are incomplete."
            )
        for metric in METRICS:
            actual = model_aggregates[metric]
            expected = expected_aggregates[model_name][metric]
            if not isinstance(actual, dict) or set(actual) != {
                "mean",
                "standard_deviation",
            }:
                raise ValueError(
                    f"Aggregate statistic {model_name}.{metric} is malformed."
                )
            for statistic in ("mean", "standard_deviation"):
                actual_value = _finite_number(
                    actual[statistic],
                    f"aggregate_statistics.{model_name}.{metric}.{statistic}",
                )
                if not math.isclose(
                    actual_value,
                    expected[statistic],
                    rel_tol=1e-12,
                    abs_tol=1e-14,
                ):
                    raise ValueError(
                        f"Aggregate {statistic} mismatch for "
                        f"{model_name}.{metric}."
                    )

    if run_summaries is not None:
        _validate_run_summaries(per_seed, run_summaries)

    return expected_aggregates


def calculate_advanced_statistics(per_seed_results):
    if not isinstance(per_seed_results, (list, tuple)):
        raise TypeError("per_seed_results must be a list or tuple.")
    if len(per_seed_results) < 2:
        raise ValueError(
            "At least two per-seed results are required to calculate "
            "standard deviation."
        )

    statistics_by_model = {}
    for model_name in MODEL_NAMES:
        statistics_by_model[model_name] = {}
        for metric in METRICS:
            values = []
            for result in per_seed_results:
                if not isinstance(result, dict):
                    raise TypeError("Each per-seed result must be a dictionary.")
                model_metrics = result.get(model_name)
                _validate_metrics(
                    model_metrics,
                    f"seed {result.get('seed')}.{model_name}",
                )
                values.append(float(model_metrics[metric]))

            mean = statistics.mean(values)
            standard_deviation = statistics.stdev(values)
            statistics_by_model[model_name][metric] = {
                "mean": mean,
                "standard_deviation": standard_deviation,
                "median": statistics.median(values),
                "minimum": min(values),
                "maximum": max(values),
                "coefficient_of_variation": (
                    standard_deviation / abs(mean) if mean != 0 else None
                ),
            }

    return statistics_by_model


def _validate_run_summaries(per_seed, run_summaries):
    if not isinstance(run_summaries, list):
        raise TypeError("run_summaries must be a list.")
    if len(run_summaries) != len(RUN_SEEDS) * len(MODEL_NAMES):
        raise ValueError("Expected one run summary for each seed and model.")

    expected = {
        (result["seed"], model_name): result[model_name]
        for result in per_seed
        for model_name in MODEL_NAMES
    }
    found = set()

    for run in run_summaries:
        if not isinstance(run, dict):
            raise TypeError("Each run summary must be a dictionary.")
        key = (run.get("seed"), run.get("model"))
        if key not in expected or key in found:
            raise ValueError(f"Unexpected or duplicate run summary: {key}.")
        found.add(key)

        model_name = key[1]
        adaptive = model_name == "experiment_C_adaptive"
        if (
            run.get("epochs") != 500
            or run.get("adaptive_pde_sampling") is not adaptive
            or run.get("n_pde_candidates") != (1024 if adaptive else None)
            or run.get("adaptive_fraction") != (0.75 if adaptive else None)
        ):
            raise ValueError(f"Run configuration mismatch for {key}.")

        metrics = run.get("metrics")
        _validate_metrics(metrics, f"run_summary[{key}].metrics")
        for metric in METRICS:
            if not math.isclose(
                float(metrics[metric]),
                float(expected[key][metric]),
                rel_tol=0.0,
                abs_tol=0.0,
            ):
                raise ValueError(f"Run metric mismatch for {key}.{metric}.")


def validate_robustness_outputs(output_dir=INPUT_DIR):
    output_dir = Path(output_dir)
    summary = _read_json(output_dir / "robustness_summary.json")
    run_summaries = []

    for seed in RUN_SEEDS:
        for model_name in MODEL_NAMES:
            model_dir = output_dir / f"seed_{seed}" / model_name
            run_summaries.append(_read_json(model_dir / "run_summary.json"))

    aggregates = validate_robustness_summary(summary, run_summaries)

    physics = HeatEquation()
    test_points, test_targets = generate_analytical_dataset(
        n_samples=summary["evaluation"]["samples"],
        diffusion=physics.diffusion,
        seed=summary["evaluation"]["seed"],
    )

    per_seed = {result["seed"]: result for result in summary["per_seed_results"]}
    for seed in RUN_SEEDS:
        for model_name in MODEL_NAMES:
            model_dir = output_dir / f"seed_{seed}" / model_name
            checkpoint_path = model_dir / "pinn_model.pth"
            history_path = model_dir / "training_history.pt"
            if not checkpoint_path.is_file() or not history_path.is_file():
                raise FileNotFoundError(
                    f"Missing checkpoint or training history for "
                    f"seed {seed}, {model_name}."
                )

            model = PINN()
            state_dict = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(state_dict)
            model.eval()
            with torch.no_grad():
                predictions = model(test_points)
            measured_metrics = calculate_metrics(predictions, test_targets)

            history = torch.load(
                history_path,
                map_location="cpu",
                weights_only=True,
            )
            validation_history = history.get("validation_loss")
            if not isinstance(validation_history, list) or not validation_history:
                raise ValueError(
                    f"Missing validation history for seed {seed}, {model_name}."
                )
            measured_metrics["validation_loss"] = _finite_number(
                validation_history[-1],
                f"history[{seed}][{model_name}].validation_loss",
            )

            saved_metrics = per_seed[seed][model_name]
            for metric in METRICS:
                if not math.isclose(
                    measured_metrics[metric],
                    float(saved_metrics[metric]),
                    rel_tol=1e-6,
                    abs_tol=1e-8,
                ):
                    raise ValueError(
                        f"Checkpoint/history metric mismatch for "
                        f"seed {seed}, {model_name}, {metric}."
                    )

    return summary, aggregates


def create_comparison_plots(summary, output_dir=OUTPUT_DIR):
    validate_robustness_summary(summary)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(
            f"Plot directory already exists; refusing to overwrite: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=False)

    seeds = summary["training_seeds"]
    positions = list(range(len(seeds)))
    colors = {
        "baseline": "#1f77b4",
        "experiment_C_adaptive": "#ff7f0e",
    }
    labels = {
        "baseline": "Baseline (uniform PDE sampling)",
        "experiment_C_adaptive": "Experiment C (adaptive PDE sampling)",
    }
    results_by_model = {
        model_name: [
            result[model_name] for result in summary["per_seed_results"]
        ]
        for model_name in MODEL_NAMES
    }

    plot_paths = []
    for metric, (filename, ylabel, title) in PLOT_METRICS.items():
        figure, axis = plt.subplots(figsize=(8, 5))
        for model_name in MODEL_NAMES:
            values = [result[metric] for result in results_by_model[model_name]]
            axis.plot(
                positions,
                values,
                marker="o",
                linewidth=2,
                label=labels[model_name],
                color=colors[model_name],
            )

        axis.set_xticks(positions, [str(seed) for seed in seeds])
        axis.set_xlabel("Training seed")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(True, alpha=0.3)
        axis.legend()
        figure.tight_layout()
        plot_path = output_dir / filename
        figure.savefig(plot_path, dpi=200)
        plt.close(figure)
        plot_paths.append(plot_path)

    return plot_paths


def main():
    summary, aggregates = validate_robustness_outputs()
    plot_paths = create_comparison_plots(summary)

    print("Validated all 6 run summaries against their checkpoints and histories.")
    print(json.dumps(aggregates, indent=4, allow_nan=False))
    print("Comparison plots:")
    for path in plot_paths:
        print(path)


if __name__ == "__main__":
    main()
