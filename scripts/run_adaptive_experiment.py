
import sys
import json
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.trainer import train_pinn
from src.training.sampling import sample_collocation_points
from src.physics.heat_equation import HeatEquation
from src.data.data_generator import generate_analytical_dataset
from src.evaluation.metrics import calculate_metrics
from src.models import pinn_model


DATASET_PATH = ROOT / "results" / "datasets" / "thermal_dataset.pt"
BASELINE_PATH = ROOT / "results" / "models" / "baseline" / "pinn_model.pth"

OUTPUT_DIR = ROOT / "results" / "experiments" / "experiment_C_adaptive"

EPOCHS = 500
EVALUATION_SAMPLES = 5000
EVALUATION_SEED = 2026
TRAINING_SEED = 42


def get_model_class():
    model_classes = [
        value
        for value in vars(pinn_model).values()
        if isinstance(value, type)
        and issubclass(value, nn.Module)
        and value is not nn.Module
    ]

    if len(model_classes) != 1:
        raise RuntimeError(
            "Expected exactly one neural network class "
            "in src/models/pinn_model.py"
        )

    return model_classes[0]


def load_model(model_path, device):
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = get_model_class()().to(device)

    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def evaluate_constraints(model, device):
    axis = torch.linspace(0, 1, 12)

    X, Y, Z = torch.meshgrid(
        axis,
        axis,
        axis,
        indexing="ij",
    )

    x = X.reshape(-1)
    y = Y.reshape(-1)
    z = Z.reshape(-1)

    initial_points = torch.stack(
        [x, y, z, torch.zeros_like(x)],
        dim=1,
    ).to(device)

    initial_targets = (
        torch.sin(torch.pi * x)
        * torch.sin(torch.pi * y)
        * torch.sin(torch.pi * z)
    ).unsqueeze(1).to(device)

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

    boundary_points = torch.cat(
        boundary_results,
        dim=0,
    ).to(device)

    with torch.no_grad():
        initial_predictions = model(initial_points)
        boundary_predictions = model(boundary_points)

    return {
        "initial_condition": calculate_metrics(
            initial_predictions,
            initial_targets,
        ),
        "boundary_conditions_all_faces_all_times": calculate_metrics(
            boundary_predictions,
            torch.zeros_like(boundary_predictions),
        ),
    }


def evaluate_model(
    model,
    evaluation_points,
    evaluation_targets,
    device,
):
    model.eval()

    with torch.no_grad():
        predictions = model(evaluation_points)

    prediction_metrics = calculate_metrics(
        predictions,
        evaluation_targets,
    )

    constraint_metrics = evaluate_constraints(
        model,
        device,
    )

    return {
        "independent_prediction_metrics": prediction_metrics,
        "constraint_metrics": constraint_metrics,
    }


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    if not BASELINE_PATH.exists():
        raise FileNotFoundError(
            f"Baseline checkpoint not found: {BASELINE_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    dataset = torch.load(
        DATASET_PATH,
        map_location="cpu",
        weights_only=True,
    )

    points = dataset["points"]
    temperatures = dataset["temperatures"]

    physics = HeatEquation()

    evaluation_points, evaluation_targets = (
        generate_analytical_dataset(
            n_samples=EVALUATION_SAMPLES,
            diffusion=physics.diffusion,
            seed=EVALUATION_SEED,
        )
    )

    evaluation_points = evaluation_points.to(device)
    evaluation_targets = evaluation_targets.to(device)

    # Evaluate the existing baseline without modifying it.
    print("\nLoading baseline model...")

    baseline_model = load_model(
        BASELINE_PATH,
        device,
    )

    print("Evaluating baseline...")

    baseline_results = evaluate_model(
        baseline_model,
        evaluation_points,
        evaluation_targets,
        device,
    )

    del baseline_model

    # Train Experiment C using residual-based adaptive sampling.
    print("\n========== EXPERIMENT C: ADAPTIVE SAMPLING ==========")

    adaptive_model, history = train_pinn(
        points=points,
        temperatures=temperatures,
        epochs=EPOCHS,
        learning_rate=0.001,
        batch_size=256,
        n_pde=256,
        n_initial=128,
        n_boundary=128,
        validation_fraction=0.2,
        seed=TRAINING_SEED,
        device=device,
        lambda_pde=1.0,
        lambda_ic=1.0,
        lambda_bc=1.0,
        adaptive_pde_sampling=True,
        n_pde_candidates=1024,
        adaptive_fraction=0.75,
    )

    model_path = OUTPUT_DIR / "pinn_model.pth"
    history_path = OUTPUT_DIR / "training_history.pt"

    torch.save(
        adaptive_model.state_dict(),
        model_path,
    )

    torch.save(
        history,
        history_path,
    )

    print("\nEvaluating adaptive model...")

    adaptive_results = evaluate_model(
        adaptive_model,
        evaluation_points,
        evaluation_targets,
        device,
    )

    # Calculate metric differences: adaptive minus baseline.
    baseline_metrics = baseline_results[
        "independent_prediction_metrics"
    ]

    adaptive_metrics = adaptive_results[
        "independent_prediction_metrics"
    ]

    metric_differences = {}

    for metric in [
        "mae",
        "rmse",
        "max_absolute_error",
        "relative_l2_error",
    ]:
        baseline_value = baseline_metrics[metric]
        adaptive_value = adaptive_metrics[metric]

        if baseline_value is None or adaptive_value is None:
            metric_differences[metric] = None
        else:
            metric_differences[metric] = (
                adaptive_value - baseline_value
            )

    summary = {
        "experiment": "experiment_C_adaptive",
        "description": (
            "Residual-based adaptive PDE collocation sampling"
        ),
        "reference": "Analytical heat-equation solution",
        "epochs": EPOCHS,
        "dataset_samples": len(points),
        "evaluation_samples": EVALUATION_SAMPLES,
        "evaluation_seed": EVALUATION_SEED,
        "training_seed": TRAINING_SEED,
        "device": str(device),
        "configuration": {
            "learning_rate": 0.001,
            "batch_size": 256,
            "n_pde": 256,
            "n_pde_candidates": 1024,
            "adaptive_fraction": 0.75,
            "exploration_fraction": 0.25,
            "n_initial": 128,
            "n_boundary": 128,
            "lambda_pde": 1.0,
            "lambda_ic": 1.0,
            "lambda_bc": 1.0,
        },
        "final_training_losses": {
            "total": history["total_loss"][-1],
            "data": history["data_loss"][-1],
            "pde": history["pde_loss"][-1],
            "initial": history["initial_loss"][-1],
            "boundary": history["boundary_loss"][-1],
            "validation": history["validation_loss"][-1],
        },
        "baseline": baseline_results,
        "adaptive": adaptive_results,
        "metric_differences_adaptive_minus_baseline": (
            metric_differences
        ),
    }

    summary_path = OUTPUT_DIR / "experiment_summary.json"

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n========== BASELINE METRICS ==========")
    print(json.dumps(baseline_results, indent=4))

    print("\n========== ADAPTIVE METRICS ==========")
    print(json.dumps(adaptive_results, indent=4))

    print("\n========== METRIC DIFFERENCES ==========")
    print(json.dumps(metric_differences, indent=4))

    print("\nExperiment C completed.")
    print("Model:", model_path)
    print("History:", history_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
