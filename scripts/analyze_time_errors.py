
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.pinn_model import PINN
from src.physics.heat_equation import HeatEquation
from src.evaluation.time_analysis import evaluate_time_slices


RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = RESULTS_DIR / "evaluations"

MODEL_PATHS = {
    "baseline": (
        RESULTS_DIR / "models" / "baseline" / "pinn_model.pth"
    ),
    "experiment_C_adaptive": (
        RESULTS_DIR / "experiments"
        / "experiment_C_adaptive"
        / "pinn_model.pth"
    ),
}

TIME_POINTS = [
    0.0, 0.1, 0.2, 0.3, 0.4,
    0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
]

SAMPLES = 5000
SEED = 2026


def load_model(model_path, device):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    model = PINN().to(device)

    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    diffusion = HeatEquation().diffusion
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {
        "project": "AeroTwin",
        "evaluation_reference": "Analytical heat-equation solution",
        "diffusion": diffusion,
        "time_points": TIME_POINTS,
        "spatial_samples": SAMPLES,
        "random_seed": SEED,
        "device": str(device),
        "models": {},
    }

    for model_name, model_path in MODEL_PATHS.items():
        print(f"\nEvaluating {model_name}...")

        model = load_model(model_path, device)

        evaluation = evaluate_time_slices(
            model=model,
            diffusion=diffusion,
            time_points=TIME_POINTS,
            n_spatial_samples=SAMPLES,
            seed=SEED,
            device=device,
        )

        results["models"][model_name] = evaluation

        print(
            f"{'Time':<10}{'MAE':<15}{'RMSE':<15}"
            f"{'Max Error':<15}"
        )

        for item in evaluation["time_slices"]:
            print(
                f"{item['time']:<10.1f}"
                f"{item['mae']:<15.6f}"
                f"{item['rmse']:<15.6f}"
                f"{item['max_absolute_error']:<15.6f}"
            )

    output_path = OUTPUT_DIR / "time_error_analysis.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, allow_nan=False)

    print("\nTIME-DEPENDENT EVALUATION COMPLETED")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
