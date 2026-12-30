
import sys
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.trainer import train_pinn
from src.data.data_generator import load_dataset
from src.physics.heat_equation import HeatEquation
from src.data.data_generator import generate_analytical_dataset
from src.evaluation.metrics import calculate_metrics
from src.io_utils import (
    ensure_paths_available,
    save_json_exclusive,
    save_torch_exclusive,
    staged_output_directory,
)
from src.models.checkpoint import save_checkpoint


DATASET_PATH = ROOT / "results" / "datasets" / "thermal_dataset.pt"
OUTPUT_DIR = ROOT / "results" / "experiments"

EPOCHS = 500
EVALUATION_SAMPLES = 5000
EVALUATION_SEED = 2026




def evaluate_constraints(model, device):
    axis = torch.linspace(0, 1, 12)

    X, Y, Z = torch.meshgrid(
        axis, axis, axis, indexing="ij"
    )

    x = X.reshape(-1)
    y = Y.reshape(-1)
    z = Z.reshape(-1)

    # Initial condition.
    initial_points = torch.stack(
        [x, y, z, torch.zeros_like(x)], dim=1
    ).to(device)

    initial_targets = (
        torch.sin(torch.pi * x)
        * torch.sin(torch.pi * y)
        * torch.sin(torch.pi * z)
    ).unsqueeze(1).to(device)

    # Boundary points at multiple time values.
    boundary_results = []

    for tau in [0.0, 0.25, 0.5, 0.75, 1.0]:
        t = torch.full_like(x, tau)

        faces = [
            torch.stack([torch.zeros_like(x), y, z, t], dim=1),
            torch.stack([torch.ones_like(x), y, z, t], dim=1),
            torch.stack([x, torch.zeros_like(y), z, t], dim=1),
            torch.stack([x, torch.ones_like(y), z, t], dim=1),
            torch.stack([x, y, torch.zeros_like(z), t], dim=1),
            torch.stack([x, y, torch.ones_like(z), t], dim=1),
        ]

        boundary_results.extend(faces)

    boundary_points = torch.cat(boundary_results, dim=0).to(device)

    with torch.no_grad():
        initial_predictions = model(initial_points)
        boundary_predictions = model(boundary_points)

    initial_metrics = calculate_metrics(
        initial_predictions,
        initial_targets,
    )

    boundary_metrics = calculate_metrics(
        boundary_predictions,
        torch.zeros_like(boundary_predictions),
    )

    return {
        "initial_condition": initial_metrics,
        "boundary_conditions_all_faces_all_times": boundary_metrics,
    }


def run_experiment(
    name,
    weights,
    points,
    temperatures,
    evaluation_points,
    evaluation_targets,
    device,
):
    experiment_dir = OUTPUT_DIR / name
    ensure_paths_available((experiment_dir,))

    print(f"\n========== {name} ==========")
    print("Loss weights:", weights)

    model, history = train_pinn(
        points=points,
        temperatures=temperatures,
        epochs=EPOCHS,
        learning_rate=0.001,
        batch_size=256,
        n_pde=256,
        n_initial=128,
        n_boundary=128,
        validation_fraction=0.2,
        seed=42,
        device=device,
        lambda_pde=weights["pde"],
        lambda_ic=weights["initial"],
        lambda_bc=weights["boundary"],
    )

    model.eval()

    with torch.no_grad():
        predictions = model(evaluation_points)

    prediction_metrics = calculate_metrics(
        predictions,
        evaluation_targets,
    )

    constraint_metrics = evaluate_constraints(model, device)

    summary = {
        "experiment": name,
        "epochs": EPOCHS,
        "dataset_samples": len(points),
        "evaluation_samples": EVALUATION_SAMPLES,
        "evaluation_seed": EVALUATION_SEED,
        "training_seed": 42,
        "device": str(device),
        "loss_weights": weights,
        "final_total_loss": history["total_loss"][-1],
        "final_data_loss": history["data_loss"][-1],
        "final_pde_loss": history["pde_loss"][-1],
        "final_initial_loss": history["initial_loss"][-1],
        "final_boundary_loss": history["boundary_loss"][-1],
        "final_validation_loss": history["validation_loss"][-1],
        "independent_prediction_metrics": prediction_metrics,
        "constraint_metrics": constraint_metrics,
    }

    with staged_output_directory(experiment_dir) as staged_dir:
        save_checkpoint(model, staged_dir / "pinn_model.pth")
        save_torch_exclusive(history, staged_dir / "training_history.pt")
        save_json_exclusive(
            summary,
            staged_dir / "experiment_summary.json",
        )

    print("\nIndependent evaluation:")
    print(json.dumps(prediction_metrics, indent=4))

    print("\nConstraint evaluation:")
    print(json.dumps(constraint_metrics, indent=4))

    print("\nSaved model:", experiment_dir / "pinn_model.pth")
    print("Saved summary:", experiment_dir / "experiment_summary.json")

    return summary


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    output_paths = [OUTPUT_DIR / "experiment_comparison.json"]
    for experiment_name in ("experiment_A", "experiment_B"):
        experiment_dir = OUTPUT_DIR / experiment_name
        output_paths.extend(
            (
                experiment_dir / "pinn_model.pth",
                experiment_dir / "training_history.pt",
                experiment_dir / "experiment_summary.json",
            )
        )
    ensure_paths_available(output_paths)

    points, temperatures = load_dataset(DATASET_PATH, map_location="cpu")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    physics = HeatEquation()

    # Generate one fixed independent evaluation dataset.
        # Generate the same fixed evaluation dataset used by baseline evaluation.
    evaluation_points, evaluation_targets = generate_analytical_dataset(
        n_samples=EVALUATION_SAMPLES,
        diffusion=physics.diffusion,
        seed=EVALUATION_SEED,
    )

    evaluation_points = evaluation_points.to(device)
    evaluation_targets = evaluation_targets.to(device)

    experiments = [
        {
            "name": "experiment_A",
            "weights": {
                "pde": 1.0,
                "initial": 5.0,
                "boundary": 5.0,
            },
        },
        {
            "name": "experiment_B",
            "weights": {
                "pde": 1.0,
                "initial": 10.0,
                "boundary": 10.0,
            },
        },
    ]

    all_results = []

    for experiment in experiments:
        result = run_experiment(
            name=experiment["name"],
            weights=experiment["weights"],
            points=points,
            temperatures=temperatures,
            evaluation_points=evaluation_points,
            evaluation_targets=evaluation_targets,
            device=device,
        )

        all_results.append(result)

    comparison_path = OUTPUT_DIR / "experiment_comparison.json"

    save_json_exclusive(all_results, comparison_path)

    print("\n========== EXPERIMENTS COMPLETED ==========")
    print("Comparison saved:", comparison_path)


if __name__ == "__main__":
    main()
