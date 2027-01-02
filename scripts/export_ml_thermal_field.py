import json
import sys
from time import perf_counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.analytical_solution import analytical_solution
from src.evaluation.metrics import calculate_metrics
from src.io_utils import ensure_paths_available, save_json_exclusive
from src.models.checkpoint import load_checkpoint
from src.models.pinn_model import PINN
from src.physics.heat_equation import HeatEquation


MODEL_PATH = ROOT / "results" / "models" / "baseline" / "pinn_model.pth"
OUTPUT_PATH = ROOT / "results" / "evaluations" / "baseline" / "ml_thermal_field.json"
GRID_SIZE = 5
TIME_POINTS = [0.0, 0.25, 0.5, 0.75, 1.0]
REFERENCE_TEMPERATURE = 300.0
TEMPERATURE_SCALE = 100.0


def build_field_grid(time_points, grid_size):
    grid_points = []
    for time in time_points:
        for x in range(grid_size):
            for y in range(grid_size):
                for z in range(grid_size):
                    grid_points.append(
                        (
                            (x + 0.5) / grid_size,
                            (y + 0.5) / grid_size,
                            (z + 0.5) / grid_size,
                            time,
                        )
                    )
    return torch.tensor(grid_points, dtype=torch.float32)


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    ensure_paths_available((OUTPUT_PATH,))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(PINN(), MODEL_PATH, device)
    model.eval()

    diffusion = HeatEquation().diffusion
    points = build_field_grid(TIME_POINTS, GRID_SIZE).to(device)
    analytical = analytical_solution(points, diffusion)

    with torch.inference_mode():
        model(points)
        started = perf_counter()
        for _ in range(20):
            predictions = model(points)
        inference_seconds = (perf_counter() - started) / 20

    if predictions.shape != analytical.shape:
        raise ValueError("ML and analytical field shapes are inconsistent.")

    metrics = calculate_metrics(predictions, analytical, include_r2=True)
    all_absolute_errors = torch.abs(predictions - analytical)

    slices = []
    values_per_slice = GRID_SIZE ** 3
    for index, time in enumerate(TIME_POINTS):
        start = index * values_per_slice
        end = start + values_per_slice
        analytical_slice = analytical[start:end].detach().cpu().flatten()
        predicted_slice = predictions[start:end].detach().cpu().flatten()
        error_slice = all_absolute_errors[start:end].detach().cpu().flatten()

        slices.append(
            {
                "time": time,
                "grid_size": GRID_SIZE,
                "analytical_temperature_k": [
                    float(
                        REFERENCE_TEMPERATURE
                        + TEMPERATURE_SCALE * value.item()
                    )
                    for value in analytical_slice
                ],
                "ml_temperature_k": [
                    float(
                        REFERENCE_TEMPERATURE
                        + TEMPERATURE_SCALE * value.item()
                    )
                    for value in predicted_slice
                ],
                "absolute_error_k": [
                    float(TEMPERATURE_SCALE * value.item())
                    for value in error_slice
                ],
            }
        )

    artifact = {
        "project": "AeroTwin",
        "artifact": "analytical_vs_ml_3d_thermal_field",
        "reference": "Analytical heat-equation solution",
        "model": "baseline",
        "model_checkpoint": "results/models/baseline/pinn_model.pth",
        "diffusion": diffusion,
        "reference_temperature_k": REFERENCE_TEMPERATURE,
        "temperature_scale_k": TEMPERATURE_SCALE,
        "spatial_domain": [0.0, 1.0],
        "time_domain": [0.0, 1.0],
        "grid_size": GRID_SIZE,
        "cells_per_time": values_per_slice,
        "device": str(device),
        "inference": {
            "batch_samples": points.shape[0],
            "warmup_batches": 1,
            "measured_batches": 20,
            "average_seconds": inference_seconds,
            "average_milliseconds": inference_seconds * 1000.0,
        },
        "comparison_metrics": metrics,
        "time_slices": slices,
    }

    save_json_exclusive(artifact, OUTPUT_PATH)
    print(json.dumps(artifact["comparison_metrics"], indent=4))
    print("Saved 3D ML thermal field:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
