import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_robustness import validate_robustness_outputs
from scripts.evaluate_robustness import MODEL_NAMES
from src.data.data_generator import generate_analytical_dataset
from src.models.pinn_model import PINN
from src.physics.heat_equation import HeatEquation


INPUT_DIR = ROOT / "results" / "robustness_evaluation"
OUTPUT_PATH = ROOT / "results" / "prediction_error_distribution.json"
DISTRIBUTION_METRICS = (
    "median_absolute_error",
    "p90_absolute_error",
    "p95_absolute_error",
    "p99_absolute_error",
    "max_absolute_error",
)


def calculate_error_distribution(predictions, targets):
    if not isinstance(predictions, torch.Tensor):
        raise TypeError("predictions must be a torch.Tensor.")
    if not isinstance(targets, torch.Tensor):
        raise TypeError("targets must be a torch.Tensor.")
    if predictions.shape != targets.shape:
        raise ValueError("predictions and targets must have the same shape.")
    if predictions.numel() == 0:
        raise ValueError("predictions and targets cannot be empty.")
    if not torch.isfinite(predictions).all():
        raise ValueError("predictions contain non-finite values.")
    if not torch.isfinite(targets).all():
        raise ValueError("targets contain non-finite values.")

    absolute_errors = (predictions - targets).abs().reshape(-1)
    quantiles = torch.quantile(
        absolute_errors,
        torch.tensor(
            [0.5, 0.9, 0.95, 0.99],
            dtype=absolute_errors.dtype,
            device=absolute_errors.device,
        ),
    )
    results = {
        "median_absolute_error": quantiles[0].item(),
        "p90_absolute_error": quantiles[1].item(),
        "p95_absolute_error": quantiles[2].item(),
        "p99_absolute_error": quantiles[3].item(),
        "max_absolute_error": absolute_errors.max().item(),
    }

    for metric, value in results.items():
        if not math.isfinite(value):
            raise ValueError(f"{metric} is non-finite.")
    return results


def generate_error_distribution_report(
    summary,
    checkpoint_dir,
    output_path,
    device=None,
):
    if not isinstance(summary, dict):
        raise TypeError("summary must be a dictionary.")
    seeds = summary.get("training_seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("summary must include training_seeds.")
    if summary.get("models") != list(MODEL_NAMES):
        raise ValueError("summary must include both robustness models.")

    evaluation = summary.get("evaluation")
    if not isinstance(evaluation, dict):
        raise ValueError("summary must include evaluation metadata.")
    n_samples = evaluation.get("samples")
    evaluation_seed = evaluation.get("seed")
    if (
        isinstance(n_samples, bool)
        or not isinstance(n_samples, int)
        or n_samples <= 0
    ):
        raise ValueError("evaluation.samples must be a positive integer.")
    if isinstance(evaluation_seed, bool) or not isinstance(evaluation_seed, int):
        raise ValueError("evaluation.seed must be an integer.")

    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing error distribution output: "
            f"{output_path}"
        )

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")

    points, targets = generate_analytical_dataset(
        n_samples=n_samples,
        diffusion=HeatEquation().diffusion,
        seed=evaluation_seed,
    )
    points = points.to(device)
    targets = targets.to(device)
    checkpoint_dir = Path(checkpoint_dir)
    per_seed_results = []

    for seed in seeds:
        seed_result = {"seed": seed}
        for model_name in MODEL_NAMES:
            checkpoint_path = (
                checkpoint_dir
                / f"seed_{seed}"
                / model_name
                / "pinn_model.pth"
            )
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Model checkpoint not found: {checkpoint_path}"
                )
            model = PINN().to(device)
            state_dict = torch.load(
                checkpoint_path,
                map_location=device,
                weights_only=True,
            )
            model.load_state_dict(state_dict)
            model.eval()
            with torch.no_grad():
                predictions = model(points)
            seed_result[model_name] = calculate_error_distribution(
                predictions,
                targets,
            )
            del model
        per_seed_results.append(seed_result)

    report = {
        "analysis": "absolute_prediction_error_distribution",
        "reference": evaluation.get("reference"),
        "evaluation": {
            "samples": n_samples,
            "seed": evaluation_seed,
            "shared_independent_test_set": True,
            "device": str(device),
        },
        "training_seeds": seeds,
        "models": list(MODEL_NAMES),
        "metrics": list(DISTRIBUTION_METRICS),
        "per_seed_results": per_seed_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "x", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)
    return report


def main():
    summary, _ = validate_robustness_outputs(INPUT_DIR)
    report = generate_error_distribution_report(
        summary=summary,
        checkpoint_dir=INPUT_DIR,
        output_path=OUTPUT_PATH,
    )
    print(json.dumps(report, indent=4, allow_nan=False))
    print("Saved prediction error distributions:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
