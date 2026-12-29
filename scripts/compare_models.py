
import sys
import json
import math
from pathlib import Path

import torch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.pinn_model import PINN
from src.physics.heat_equation import HeatEquation
from src.data.data_generator import generate_analytical_dataset
from src.data.analytical_solution import analytical_solution
from src.evaluation.metrics import calculate_metrics
from src.io_utils import (
    ensure_paths_available,
    save_figure_exclusive,
    save_json_exclusive,
)
from src.models.checkpoint import load_checkpoint


RESULTS_DIR = ROOT / "results"
BASELINE_DIR = RESULTS_DIR / "models" / "baseline"
EXPERIMENTS_DIR = RESULTS_DIR / "experiments"
MODELS_DIR = RESULTS_DIR / "models"

OUTPUT_DIR = RESULTS_DIR / "evaluations"
PLOT_DIR = RESULTS_DIR / "plots"

EVALUATION_SAMPLES = 5000
EVALUATION_SEED = 2026
GRID_SIZE = 30
BOUNDARY_TIMES = [0.0, 0.25, 0.5, 0.75, 1.0]

MODEL_CONFIGS = {
    "baseline": {
        "model_path": MODELS_DIR / "baseline" / "pinn_model.pth",
        "summary_path": BASELINE_DIR / "training_summary.json",
    },
    "experiment_A": {
        "model_path": EXPERIMENTS_DIR / "experiment_A" / "pinn_model.pth",
        "summary_path": EXPERIMENTS_DIR / "experiment_A" / "experiment_summary.json",
    },
    "experiment_B": {
        "model_path": EXPERIMENTS_DIR / "experiment_B" / "pinn_model.pth",
        "summary_path": EXPERIMENTS_DIR / "experiment_B" / "experiment_summary.json",
    },
    "experiment_C_adaptive": {
        "model_path": EXPERIMENTS_DIR / "experiment_C_adaptive" / "pinn_model.pth",
        "summary_path": EXPERIMENTS_DIR / "experiment_C_adaptive" / "experiment_summary.json",
    },
}


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file, parse_constant=_reject_json_constant)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _reject_json_constant(value):
    raise ValueError(f"Non-finite JSON value is not allowed: {value}")


def _validate_finite_number(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number.")


def load_model(model_path, device):
    model = load_checkpoint(PINN(), model_path, device)
    model.eval()

    return model


def create_constraint_points(device):
    axis = torch.linspace(0.0, 1.0, GRID_SIZE)

    X, Y, Z = torch.meshgrid(
        axis,
        axis,
        axis,
        indexing="ij",
    )

    initial_points = torch.stack(
        [
            X.reshape(-1),
            Y.reshape(-1),
            Z.reshape(-1),
            torch.zeros(GRID_SIZE ** 3),
        ],
        dim=1,
    )

    initial_targets = analytical_solution(
        initial_points,
        HeatEquation().diffusion,
    )

    U, V = torch.meshgrid(
        axis,
        axis,
        indexing="ij",
    )

    zeros = torch.zeros_like(U)
    ones = torch.ones_like(U)

    boundary_faces = {
        "x_zero": (zeros, U, V),
        "x_one": (ones, U, V),
        "y_zero": (U, zeros, V),
        "y_one": (U, ones, V),
        "z_zero": (U, V, zeros),
        "z_one": (U, V, ones),
    }

    boundary_points = {}

    for face_name, (x, y, z) in boundary_faces.items():
        points_at_all_times = []

        for tau in BOUNDARY_TIMES:
            time_values = torch.full_like(x, tau)

            points = torch.stack(
                [
                    x.reshape(-1),
                    y.reshape(-1),
                    z.reshape(-1),
                    time_values.reshape(-1),
                ],
                dim=1,
            )

            points_at_all_times.append(points)

        boundary_points[face_name] = torch.cat(
            points_at_all_times,
            dim=0,
        )

    return (
        initial_points.to(device),
        initial_targets.to(device),
        {
            name: points.to(device)
            for name, points in boundary_points.items()
        },
    )


def evaluate_constraints(
    model,
    initial_points,
    initial_targets,
    boundary_points,
):
    with torch.no_grad():
        initial_predictions = model(initial_points)

    initial_metrics = calculate_metrics(
        initial_predictions,
        initial_targets,
    )

    face_metrics = {}
    all_boundary_predictions = []

    for face_name, points in boundary_points.items():
        with torch.no_grad():
            predictions = model(points)

        targets = torch.zeros_like(predictions)

        face_metrics[face_name] = calculate_metrics(
            predictions,
            targets,
        )

        all_boundary_predictions.append(predictions)

    combined_predictions = torch.cat(
        all_boundary_predictions,
        dim=0,
    )

    combined_targets = torch.zeros_like(combined_predictions)

    combined_boundary_metrics = calculate_metrics(
        combined_predictions,
        combined_targets,
    )

    return {
        "initial_condition": initial_metrics,
        "boundary_all_faces_all_times": combined_boundary_metrics,
        "boundary_per_face_all_times": face_metrics,
    }


def extract_training_metadata(name, summary):
    if not isinstance(summary, dict):
        raise TypeError("training summary must be a dictionary.")

    if name == "baseline":
        loss_weights = {
            "pde": 1.0,
            "initial": 1.0,
            "boundary": 1.0,
        }

        training_seed = summary["seed"]

        training_metrics = {
            "final_total_loss": summary["final_total_loss"],
            "final_data_loss": summary["final_data_loss"],
            "final_pde_loss": summary["final_pde_loss"],
            "final_initial_loss": summary["final_initial_loss"],
            "final_boundary_loss": summary["final_boundary_loss"],
            "final_validation_loss": summary["final_validation_loss"],
        }

    elif name == "experiment_C_adaptive":
        configuration = summary["configuration"]
        losses = summary["final_training_losses"]

        loss_weights = {
            "pde": configuration["lambda_pde"],
            "initial": configuration["lambda_ic"],
            "boundary": configuration["lambda_bc"],
        }

        training_seed = summary["training_seed"]

        training_metrics = {
            "final_total_loss": losses["total"],
            "final_data_loss": losses["data"],
            "final_pde_loss": losses["pde"],
            "final_initial_loss": losses["initial"],
            "final_boundary_loss": losses["boundary"],
            "final_validation_loss": losses["validation"],
        }

    else:
        loss_weights = summary["loss_weights"]
        training_seed = summary["training_seed"]

        training_metrics = {
            "final_total_loss": summary["final_total_loss"],
            "final_data_loss": summary["final_data_loss"],
            "final_pde_loss": summary["final_pde_loss"],
            "final_initial_loss": summary["final_initial_loss"],
            "final_boundary_loss": summary["final_boundary_loss"],
            "final_validation_loss": summary["final_validation_loss"],
        }

    if isinstance(training_seed, bool) or not isinstance(training_seed, int):
        raise ValueError("training seed must be an integer.")
    if training_seed < 0:
        raise ValueError("training seed must be non-negative.")
    if not isinstance(loss_weights, dict):
        raise ValueError("loss_weights must be a dictionary.")
    for key, value in loss_weights.items():
        _validate_finite_number(value, f"loss_weights.{key}")
        if value < 0:
            raise ValueError(f"loss_weights.{key} cannot be negative.")
    for key, value in training_metrics.items():
        _validate_finite_number(value, key)
        if value < 0:
            raise ValueError(f"{key} cannot be negative.")

    return loss_weights, training_seed, training_metrics


def evaluate_model(
    name,
    config,
    evaluation_points,
    evaluation_targets,
    constraint_points,
    device,
):
    print(f"\nEvaluating: {name}")

    model = load_model(config["model_path"], device)

    with torch.no_grad():
        predictions = model(evaluation_points)

    prediction_metrics = calculate_metrics(
        predictions,
        evaluation_targets,
    )

    initial_points, initial_targets, boundary_points = constraint_points

    constraint_metrics = evaluate_constraints(
        model,
        initial_points,
        initial_targets,
        boundary_points,
    )

    training_summary = load_json(config["summary_path"])

    loss_weights, training_seed, training_metrics = (
        extract_training_metadata(name, training_summary)
    )

    result = {
        "model": name,
        "epochs": training_summary["epochs"],
        "optimization_steps": training_summary.get(
            "optimization_steps",
            training_summary["epochs"],
        ),
        "updates_per_epoch": training_summary.get("updates_per_epoch", 1),
        "training_step_semantics": training_summary.get(
            "training_step_semantics",
            "Legacy summary; optimizer-update semantics were not recorded.",
        ),
        "dataset_samples": training_summary["dataset_samples"],
        "training_seed": training_seed,
        "loss_weights": loss_weights,
        "training_metrics": training_metrics,
        "independent_prediction_metrics": prediction_metrics,
        "constraint_metrics": constraint_metrics,
    }

    if name == "experiment_C_adaptive":
        result["sampling_configuration"] = training_summary[
            "configuration"
        ]

    print("MAE:", prediction_metrics["mae"])
    print("RMSE:", prediction_metrics["rmse"])
    print("Relative L2:", prediction_metrics["relative_l2_error"])

    return result


def generate_plots(results):
    names = [result["model"] for result in results]

    mae_values = [
        result["independent_prediction_metrics"]["mae"]
        for result in results
    ]

    rmse_values = [
        result["independent_prediction_metrics"]["rmse"]
        for result in results
    ]

    validation_values = [
        result["training_metrics"]["final_validation_loss"]
        for result in results
    ]

    positions = range(len(names))
    width = 0.35

    plt.figure(figsize=(10, 5))

    plt.bar(
        [position - width / 2 for position in positions],
        mae_values,
        width,
        label="MAE",
    )

    plt.bar(
        [position + width / 2 for position in positions],
        rmse_values,
        width,
        label="RMSE",
    )

    plt.xticks(list(positions), names, rotation=15)
    plt.ylabel("Error")
    plt.title("Independent Prediction Error Comparison")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    save_figure_exclusive(
        plt.gcf(),
        PLOT_DIR / "model_comparison_mae_rmse.png",
        dpi=300,
    )

    plt.close()

    plt.figure(figsize=(10, 5))
    plt.bar(names, validation_values)
    plt.xticks(rotation=15)
    plt.ylabel("Validation MSE")
    plt.title("Validation Loss Comparison")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    save_figure_exclusive(
        plt.gcf(),
        PLOT_DIR / "model_comparison_validation_loss.png",
        dpi=300,
    )

    plt.close()


def main():
    ensure_paths_available(
        (
            OUTPUT_DIR / "model_comparison.json",
            PLOT_DIR / "model_comparison_mae_rmse.png",
            PLOT_DIR / "model_comparison_validation_loss.png",
        )
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    physics = HeatEquation()

    evaluation_points, evaluation_targets = generate_analytical_dataset(
        n_samples=EVALUATION_SAMPLES,
        diffusion=physics.diffusion,
        seed=EVALUATION_SEED,
    )

    evaluation_points = evaluation_points.to(device)
    evaluation_targets = evaluation_targets.to(device)

    constraint_points = create_constraint_points(device)

    results = []

    for name, config in MODEL_CONFIGS.items():
        result = evaluate_model(
            name=name,
            config=config,
            evaluation_points=evaluation_points,
            evaluation_targets=evaluation_targets,
            constraint_points=constraint_points,
            device=device,
        )

        results.append(result)

    comparison = {
        "project": "AeroTwin",
        "evaluation_reference": "Analytical heat-equation solution",
        "evaluation_samples": EVALUATION_SAMPLES,
        "evaluation_seed": EVALUATION_SEED,
        "constraint_grid_size": GRID_SIZE,
        "boundary_evaluation_times": BOUNDARY_TIMES,
        "device": str(device),
        "models": results,
    }

    output_path = OUTPUT_DIR / "model_comparison.json"

    save_json_exclusive(comparison, output_path)

    generate_plots(results)

    print("\n========== MODEL COMPARISON COMPLETED ==========")
    print("Comparison:", output_path)
    print("Plots:")
    print(PLOT_DIR / "model_comparison_mae_rmse.png")
    print(PLOT_DIR / "model_comparison_validation_loss.png")


if __name__ == "__main__":
    main()
