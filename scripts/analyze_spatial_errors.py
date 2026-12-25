
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.pinn_model import PINN
from src.physics.heat_equation import HeatEquation
from src.evaluation.spatial_analysis import evaluate_spatial_regions


RESULTS_DIR = ROOT / "results"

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

TIME_POINTS = [0.0, 0.5, 1.0]
REGIONS_PER_AXIS = 3
SAMPLES_PER_REGION = 256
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

    output_dir = RESULTS_DIR / "evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "project": "AeroTwin",
        "evaluation_reference": "Analytical heat-equation solution",
        "diffusion": diffusion,
        "time_points": TIME_POINTS,
        "regions_per_axis": REGIONS_PER_AXIS,
        "samples_per_region": SAMPLES_PER_REGION,
        "random_seed": SEED,
        "device": str(device),
        "models": {},
    }

    for model_name, model_path in MODEL_PATHS.items():
        print(f"\nEvaluating spatial errors: {model_name}")

        model = load_model(model_path, device)

        evaluation = evaluate_spatial_regions(
            model=model,
            diffusion=diffusion,
            time_points=TIME_POINTS,
            regions_per_axis=REGIONS_PER_AXIS,
            samples_per_region=SAMPLES_PER_REGION,
            seed=SEED,
            device=device,
        )

        report["models"][model_name] = evaluation

        for time_slice in evaluation["time_slices"]:
            regions = time_slice["regions"]

            worst_region = max(
                regions,
                key=lambda region: region["mae"],
            )

            average_mae = sum(
                region["mae"] for region in regions
            ) / len(regions)

            average_rmse = sum(
                region["rmse"] for region in regions
            ) / len(regions)

            print(
                f"Time: {time_slice['time']:.1f} | "
                f"Average regional MAE: {average_mae:.6f} | "
                f"Average regional RMSE: {average_rmse:.6f}"
            )

            print(
                f"Worst region: {worst_region['region_id']} | "
                f"MAE: {worst_region['mae']:.6f} | "
                f"RMSE: {worst_region['rmse']:.6f}"
            )

    output_path = output_dir / "spatial_error_analysis.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    print("\nSPATIAL ERROR ANALYSIS COMPLETED")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
