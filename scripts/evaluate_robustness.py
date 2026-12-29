import argparse
import json
import math
import os
import pickle
import statistics
import sys
import tempfile
import uuid
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.data_generator import generate_analytical_dataset
from src.evaluation.metrics import calculate_metrics
from src.io_utils import save_json_exclusive, save_torch_exclusive
from src.models.checkpoint import load_checkpoint
from src.models.pinn_model import PINN
from src.physics.heat_equation import HeatEquation
from src.training.reproducibility import deterministic_execution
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
GPU_REPRODUCIBILITY_NOTE = (
    "CUDA results may not be bitwise-identical across PyTorch, CUDA, or "
    "hardware versions, even when deterministic kernels are requested."
)


class InvalidRunError(ValueError):
    """A persisted run is incomplete or inconsistent with its metadata."""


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


def _reject_json_constant(value):
    raise ValueError(f"Non-finite JSON value is not allowed: {value}")


def _read_json(path):
    with open(path, "r", encoding="utf-8") as file:
        value = json.load(file, parse_constant=_reject_json_constant)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _training_configuration(adaptive):
    return {
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "n_pde": N_PDE,
        "n_initial": N_INITIAL,
        "n_boundary": N_BOUNDARY,
        "validation_fraction": 0.2,
        "adaptive_pde_sampling": adaptive,
        "n_pde_candidates": 1024 if adaptive else None,
        "adaptive_fraction": 0.75 if adaptive else None,
        "optimization_steps": EPOCHS,
        "updates_per_epoch": 1,
        "training_step_semantics": (
            "Each configured epoch performs one optimizer update from a "
            "random minibatch sampled with replacement; it is not a full "
            "pass over the training split."
        ),
    }


def _metric_values_match(actual, expected):
    _validate_metric_values(actual)
    _validate_metric_values(expected)
    return all(
        math.isclose(
            float(actual[metric]),
            float(expected[metric]),
            rel_tol=1e-6,
            abs_tol=1e-8,
        )
        for metric in METRICS
    )


def _load_completed_run(
    run_dir,
    seed,
    model_name,
    adaptive,
    evaluation_points,
    evaluation_targets,
    device,
    deterministic,
):
    run_summary_path = run_dir / "run_summary.json"
    checkpoint_path = run_dir / "pinn_model.pth"
    history_path = run_dir / "training_history.pt"
    if not all(
        path.is_file()
        for path in (run_summary_path, checkpoint_path, history_path)
    ):
        raise InvalidRunError(f"Run artifacts are incomplete: {run_dir}")

    summary = _read_json(run_summary_path)
    expected_configuration = _training_configuration(adaptive)
    if (
        summary.get("seed") != seed
        or summary.get("model") != model_name
        or summary.get("epochs") != EPOCHS
        or summary.get("adaptive_pde_sampling") is not adaptive
        or summary.get("n_pde_candidates") != expected_configuration[
            "n_pde_candidates"
        ]
        or summary.get("adaptive_fraction") != expected_configuration[
            "adaptive_fraction"
        ]
        or summary.get("deterministic_execution", False) is not deterministic
    ):
        raise InvalidRunError(f"Run metadata does not match configuration: {run_dir}")
    recorded_configuration = summary.get("training_configuration")
    if (
        recorded_configuration is not None
        and recorded_configuration != expected_configuration
    ):
        raise InvalidRunError(f"Run training configuration mismatch: {run_dir}")

    history = torch.load(
        history_path,
        map_location="cpu",
        weights_only=True,
    )
    validation_history = (
        history.get("validation_loss") if isinstance(history, dict) else None
    )
    if (
        not isinstance(validation_history, list)
        or not validation_history
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in validation_history
        )
    ):
        raise InvalidRunError(f"Validation history is invalid: {history_path}")

    model = load_checkpoint(PINN(), checkpoint_path, device)
    measured_metrics = _evaluate_model(
        model,
        evaluation_points,
        evaluation_targets,
    )
    measured_metrics["validation_loss"] = float(validation_history[-1])
    saved_metrics = summary.get("metrics")
    if not _metric_values_match(measured_metrics, saved_metrics):
        raise InvalidRunError(f"Run metrics do not match checkpoint: {run_dir}")
    return measured_metrics


def _quarantine(path):
    destination = path.with_name(
        f".{path.name}.incomplete-{uuid.uuid4().hex}"
    )
    os.rename(path, destination)
    return destination


def _validate_existing_summary(summary, seeds, deterministic):
    if summary.get("experiment") != "multi_seed_robustness_evaluation":
        raise FileExistsError(
            "Output contains an unrelated robustness_summary.json; "
            "refusing to replace it."
        )
    if (
        summary.get("training_seeds") != list(seeds)
        or summary.get("deterministic_execution", False) is not deterministic
    ):
        raise FileExistsError(
            "Existing robustness summary belongs to a different run "
            "configuration; refusing to replace it."
        )
    expected_configuration = {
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
    }
    recorded_configuration = summary.get("training_configuration")
    if recorded_configuration is None:
        return False
    if recorded_configuration != expected_configuration:
        raise FileExistsError(
            "Existing robustness summary uses a different training "
            "configuration; refusing to replace it."
        )

    evaluation = summary.get("evaluation")
    if not isinstance(evaluation, dict):
        return False
    for key, expected_value in (
        ("samples", EVALUATION_SAMPLES),
        ("seed", EVALUATION_SEED),
        ("reference", "Analytical heat-equation solution"),
        ("shared_independent_test_set", True),
    ):
        if key not in evaluation:
            return False
        if evaluation[key] != expected_value:
            raise FileExistsError(
                "Existing robustness summary uses a different evaluation "
                "configuration; refusing to replace it."
            )

    per_seed_results = summary.get("per_seed_results")
    if not isinstance(per_seed_results, list) or len(per_seed_results) != len(
        seeds
    ):
        return False
    if [row.get("seed") for row in per_seed_results if isinstance(row, dict)] != list(
        seeds
    ):
        return False
    for row in per_seed_results:
        if set(row) != {"seed", *MODEL_NAMES}:
            return False
        try:
            for model_name in MODEL_NAMES:
                _validate_metric_values(row[model_name])
        except (TypeError, ValueError):
            return False

    try:
        aggregates = aggregate_results(per_seed_results)
    except (TypeError, ValueError):
        return False
    if summary.get("aggregate_statistics") != aggregates:
        return False

    return (
        summary.get("models") == list(MODEL_NAMES)
        and summary.get("standard_deviation") == "sample (ddof=1)"
        and evaluation.get("device") is not None
        and summary.get(
            "gpu_reproducibility_note",
            GPU_REPRODUCIBILITY_NOTE,
        )
        == GPU_REPRODUCIBILITY_NOTE
    )


def run_robustness_evaluation(
    seeds=RUN_SEEDS,
    output_dir=OUTPUT_DIR,
    device=None,
    deterministic=False,
):
    seeds = validate_seeds(seeds)
    output_dir = Path(output_dir)

    if not isinstance(deterministic, bool):
        raise TypeError("deterministic must be a boolean.")

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported robustness device: {device.type}")

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "robustness_summary.json"
    if summary_path.exists():
        try:
            existing_summary = _read_json(summary_path)
        except (json.JSONDecodeError, ValueError):
            _quarantine(summary_path)
        else:
            if _validate_existing_summary(
                existing_summary,
                seeds,
                deterministic,
            ):
                raise FileExistsError(
                    "A complete robustness summary already exists; "
                    "refusing to overwrite it."
                )
            _quarantine(summary_path)

    physics = HeatEquation()
    evaluation_points, evaluation_targets = generate_analytical_dataset(
        n_samples=EVALUATION_SAMPLES,
        diffusion=physics.diffusion,
        seed=EVALUATION_SEED,
    )
    evaluation_points = evaluation_points.to(device)
    evaluation_targets = evaluation_targets.to(device)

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
            seed_dir = output_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            model_dir = seed_dir / model_name
            model = None

            if model_dir.exists():
                try:
                    metrics = _load_completed_run(
                        model_dir,
                        seed,
                        model_name,
                        adaptive,
                        evaluation_points,
                        evaluation_targets,
                        device,
                        deterministic,
                    )
                except (
                    InvalidRunError,
                    FileNotFoundError,
                    json.JSONDecodeError,
                    pickle.UnpicklingError,
                    RuntimeError,
                    KeyError,
                    TypeError,
                    ValueError,
                ) as error:
                    print(
                        f"Quarantining incomplete {model_name} run for "
                        f"seed {seed}: {error}"
                    )
                    _quarantine(model_dir)
                    metrics = None
            else:
                metrics = None

            if metrics is None:
                print(f"\nTraining {model_name} with seed {seed}...")
                with tempfile.TemporaryDirectory(
                    prefix=".pending-",
                    dir=seed_dir,
                ) as temporary_directory:
                    staged_model_dir = (
                        Path(temporary_directory) / model_name
                    )
                    staged_model_dir.mkdir()
                    with deterministic_execution(device, deterministic):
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
                            raise ValueError(
                                "Training returned no validation loss values."
                            )

                        metrics = _evaluate_model(
                            model,
                            evaluation_points,
                            evaluation_targets,
                        )
                        metrics["validation_loss"] = float(
                            history["validation_loss"][-1]
                        )
                        _validate_metric_values(metrics)

                    save_torch_exclusive(
                        model.state_dict(),
                        staged_model_dir / "pinn_model.pth",
                    )
                    save_torch_exclusive(
                        history,
                        staged_model_dir / "training_history.pt",
                    )
                    save_json_exclusive(
                        {
                            "seed": seed,
                            "model": model_name,
                            "epochs": EPOCHS,
                            "metrics": metrics,
                            "adaptive_pde_sampling": adaptive,
                            "n_pde_candidates": (
                                1024 if adaptive else None
                            ),
                            "adaptive_fraction": (
                                0.75 if adaptive else None
                            ),
                            "deterministic_execution": deterministic,
                            "training_configuration": (
                                _training_configuration(adaptive)
                            ),
                        },
                        staged_model_dir / "run_summary.json",
                    )
                    os.rename(staged_model_dir, model_dir)

            seed_result[model_name] = metrics
            if model is not None:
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
        "deterministic_execution": deterministic,
        "gpu_reproducibility_note": GPU_REPRODUCIBILITY_NOTE,
        "standard_deviation": "sample (ddof=1)",
        "per_seed_results": per_seed_results,
        "aggregate_statistics": aggregate_results(per_seed_results),
    }

    save_json_exclusive(summary, summary_path)
    print("\nRobustness summary:", summary_path)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train and evaluate the multi-seed PINN robustness runs."
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Request deterministic PyTorch kernels where supported.",
    )
    arguments = parser.parse_args(argv)
    run_robustness_evaluation(
        output_dir=OUTPUT_DIR,
        deterministic=arguments.deterministic,
    )


if __name__ == "__main__":
    main()
