import json
import math
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.data_generator import generate_analytical_dataset
from src.evaluation.metrics import calculate_metrics
from src.physics.heat_equation import HeatEquation
from src.training.trainer import train_pinn


OUTPUT_DIR = ROOT / "results" / "robustness_evaluation"
RUN_SEEDS = (42, 2026, 7)
EPOCHS = 500
LEARNING_RATE = 0.001
BATCH_SIZE = 256
N_PDE = 256
N_INITIAL = 128
N_BOUNDARY = 128
DATASET_SAMPLES = 10000
EVALUATION_SAMPLES = 5000
EVALUATION_SEED = 314159
METRICS = (
    "mae",
    "rmse",
    "max_absolute_error",
    "relative_l2_error",
    "validation_loss",
)
MODEL_NAMES = ("baseline", "experiment_C_adaptive")


def validate_seeds(seeds):
    if isinstance(seeds, (str, bytes)):
        raise TypeError("seeds must be a sequence of integers.")

    try:
        seeds = tuple(seeds)
    except TypeError as error:
        raise TypeError("seeds must be a sequence of integers.") from error

    if len(seeds) < 2:
        raise ValueError("At least two seeds are required.")

    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise TypeError("Each seed must be an integer.")
    if any(seed < 0 for seed in seeds):
        raise ValueError("Each seed must be non-negative.")

    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique.")

    if EVALUATION_SEED in seeds:
        raise ValueError("The evaluation seed must differ from training seeds.")

    return seeds


def _validate_metric_values(metrics):
    if not isinstance(metrics, dict):
        raise TypeError("Each model result must be a dictionary.")

    for metric in METRICS:
        value = metrics.get(metric)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"Metric '{metric}' must be a finite number."
            )


def aggregate_results(per_seed_results):
    if not isinstance(per_seed_results, (list, tuple)):
        raise TypeError("per_seed_results must be a list or tuple.")

    if len(per_seed_results) < 2:
        raise ValueError("At least two per-seed results are required.")

    aggregates = {}
    for model_name in MODEL_NAMES:
        aggregates[model_name] = {}
        for metric in METRICS:
            values = []
            for result in per_seed_results:
                if not isinstance(result, dict):
                    raise TypeError("Each per-seed result must be a dictionary.")

                model_metrics = result.get(model_name)
                _validate_metric_values(model_metrics)
                values.append(float(model_metrics[metric]))

            aggregates[model_name][metric] = {
                "mean": statistics.mean(values),
                "standard_deviation": statistics.stdev(values),
            }

    return aggregates


def _evaluate_model(model, evaluation_points, evaluation_targets):
    model.eval()
    with torch.no_grad():
        predictions = model(evaluation_points)
    return calculate_metrics(predictions, evaluation_targets)


def _save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, allow_nan=False)


def run_robustness_evaluation(
    seeds=RUN_SEEDS,
    output_dir=OUTPUT_DIR,
    device=None,
):
    seeds = validate_seeds(seeds)
    output_dir = Path(output_dir)

    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: "
            f"{output_dir}"
        )

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")

    physics = HeatEquation()
    evaluation_points, evaluation_targets = generate_analytical_dataset(
        n_samples=EVALUATION_SAMPLES,
        diffusion=physics.diffusion,
        seed=EVALUATION_SEED,
    )
    evaluation_points = evaluation_points.to(device)
    evaluation_targets = evaluation_targets.to(device)

    output_dir.mkdir(parents=True, exist_ok=False)
    per_seed_results = []

    for seed in seeds:
        points, temperatures = generate_analytical_dataset(
            n_samples=DATASET_SAMPLES,
            diffusion=physics.diffusion,
            seed=seed,
        )
        seed_result = {"seed": seed}

        for model_name, adaptive in (
            ("baseline", False),
            ("experiment_C_adaptive", True),
        ):
            print(f"\nTraining {model_name} with seed {seed}...")
            model, history = train_pinn(
                points=points,
                temperatures=temperatures,
                epochs=EPOCHS,
                learning_rate=LEARNING_RATE,
                batch_size=BATCH_SIZE,
                n_pde=N_PDE,
                n_initial=N_INITIAL,
                n_boundary=N_BOUNDARY,
                validation_fraction=0.2,
                seed=seed,
                device=device,
                lambda_pde=1.0,
                lambda_ic=1.0,
                lambda_bc=1.0,
                adaptive_pde_sampling=adaptive,
                n_pde_candidates=1024,
                adaptive_fraction=0.75,
            )

            if not history.get("validation_loss"):
                raise ValueError("Training returned no validation loss values.")

            metrics = _evaluate_model(
                model,
                evaluation_points,
                evaluation_targets,
            )
            metrics["validation_loss"] = float(
                history["validation_loss"][-1]
            )
            _validate_metric_values(metrics)
            seed_result[model_name] = metrics

            model_dir = output_dir / f"seed_{seed}" / model_name
            model_dir.mkdir(parents=True)
            torch.save(model.state_dict(), model_dir / "pinn_model.pth")
            torch.save(history, model_dir / "training_history.pt")
            _save_json(
                {
                    "seed": seed,
                    "model": model_name,
                    "epochs": EPOCHS,
                    "metrics": metrics,
                    "adaptive_pde_sampling": adaptive,
                    "n_pde_candidates": 1024 if adaptive else None,
                    "adaptive_fraction": 0.75 if adaptive else None,
                },
                model_dir / "run_summary.json",
            )

            del model

        per_seed_results.append(seed_result)

    summary = {
        "experiment": "multi_seed_robustness_evaluation",
        "models": list(MODEL_NAMES),
        "training_seeds": list(seeds),
        "training_configuration": {
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "n_pde": N_PDE,
            "n_initial": N_INITIAL,
            "n_boundary": N_BOUNDARY,
            "dataset_samples": DATASET_SAMPLES,
            "validation_fraction": 0.2,
            "experiment_C": {
                "n_pde_candidates": 1024,
                "adaptive_fraction": 0.75,
            },
        },
        "evaluation": {
            "reference": "Analytical heat-equation solution",
            "samples": EVALUATION_SAMPLES,
            "seed": EVALUATION_SEED,
            "shared_independent_test_set": True,
            "device": str(device),
        },
        "standard_deviation": "sample (ddof=1)",
        "per_seed_results": per_seed_results,
        "aggregate_statistics": aggregate_results(per_seed_results),
    }

    summary_path = output_dir / "robustness_summary.json"
    _save_json(summary, summary_path)
    print("\nRobustness summary:", summary_path)
    return summary


def main():
    run_robustness_evaluation()


if __name__ == "__main__":
    main()
