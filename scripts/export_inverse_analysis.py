import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.analytical_solution import analytical_solution
from src.inverse.diffusion_estimator import (
    estimate_diffusion,
    generate_mock_sensors,
)
from src.io_utils import ensure_paths_available, save_json_exclusive
from src.physics.heat_equation import HeatEquation


OUTPUT_PATH = (
    ROOT
    / "results"
    / "evaluations"
    / "baseline"
    / "inverse_analysis.json"
)
SENSOR_COUNT = 64
NOISE_STD = 0.002
SEED = 2027


def physical_conductivity(diffusion, rho, cp, length_scale, time_scale):
    return diffusion * rho * cp * length_scale ** 2 / time_scale


def main():
    ensure_paths_available((OUTPUT_PATH,))

    physics = HeatEquation()
    true_diffusion = physics.diffusion
    points, observed = generate_mock_sensors(
        n_sensors=SENSOR_COUNT,
        true_diffusion=true_diffusion,
        noise_std=NOISE_STD,
        seed=SEED,
    )
    clean = analytical_solution(points, true_diffusion)
    result = estimate_diffusion(
        points,
        observed,
        initial_diffusion=0.0015,
        true_diffusion=true_diffusion,
        iterations=300,
        bootstrap_samples=12,
        seed=SEED,
    )

    estimated = result["estimated_diffusion"]
    true_k = physical_conductivity(
        true_diffusion,
        physics.rho,
        physics.cp,
        physics.length_scale,
        physics.time_scale,
    )
    estimated_k = physical_conductivity(
        estimated,
        physics.rho,
        physics.cp,
        physics.length_scale,
        physics.time_scale,
    )

    sensor_records = []
    for index in range(SENSOR_COUNT):
        point = points[index]
        sensor_records.append(
            {
                "sensor_id": f"S{index + 1:03d}",
                "x": float(point[0].item()),
                "y": float(point[1].item()),
                "z": float(point[2].item()),
                "tau": float(point[3].item()),
                "clean_temperature": float(clean[index, 0].item()),
                "observed_temperature": float(observed[index, 0].item()),
            }
        )

    artifact = {
        "project": "AeroTwin",
        "artifact": "inverse_diffusion_recovery",
        "reference": "Mock sensor data from the analytical heat solution",
        "recovery": {
            "method": "Differentiable least-squares fitting over dimensionless diffusion",
            "seed": SEED,
            "sensor_count": SENSOR_COUNT,
            "noise_std_normalized": NOISE_STD,
            "iterations": 300,
            "bootstrap_samples": 12,
            "initial_diffusion": result["initial_diffusion"],
            "true_diffusion": true_diffusion,
            "estimated_diffusion": estimated,
            "diffusion_absolute_error": result["absolute_error"],
            "diffusion_relative_error": result["relative_error"],
            "uncertainty_std": result["uncertainty_std"],
            "confidence_style": "bootstrap standard deviation across resampled sensor sets",
            "sensor_mae": result["sensor_mae"],
            "sensor_rmse": result["sensor_rmse"],
        },
        "physical_parameters": {
            "rho": physics.rho,
            "cp": physics.cp,
            "length_scale": physics.length_scale,
            "time_scale": physics.time_scale,
            "true_conductivity": true_k,
            "estimated_conductivity": estimated_k,
            "conductivity_relative_error": abs(estimated_k - true_k) / true_k,
        },
        "loss_history": result["loss_history"],
        "bootstrap_estimates": result["bootstrap_estimates"],
        "sensors": sensor_records,
    }

    save_json_exclusive(artifact, OUTPUT_PATH)
    print(json.dumps(artifact["recovery"], indent=4))
    print("Saved inverse analysis:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
