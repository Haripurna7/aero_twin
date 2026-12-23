
import sys
import json
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import pinn_model
from src.physics.heat_equation import HeatEquation
from src.data.analytical_solution import analytical_solution


MODEL_PATH = ROOT / "results" / "models" / "baseline" / "pinn_model.pth"
OUTPUT_DIR = ROOT / "results" / "plots"

GRID_SIZE = 100
Z_VALUE = 0.5
TIME_POINTS = [0.1, 0.5, 1.0]


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Identify the neural network class.
    model_classes = [
        value
        for value in vars(pinn_model).values()
        if isinstance(value, type)
        and issubclass(value, nn.Module)
        and value is not nn.Module
    ]

    if len(model_classes) != 1:
        raise RuntimeError("Could not uniquely identify the PINN model class.")

    model = model_classes[0]().to(device)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    diffusion = HeatEquation().diffusion

    # Create a 2D spatial grid at Z = 0.5.
    x = torch.linspace(0, 1, GRID_SIZE)
    y = torch.linspace(0, 1, GRID_SIZE)

    X, Y = torch.meshgrid(x, y, indexing="ij")

    x_flat = X.reshape(-1)
    y_flat = Y.reshape(-1)
    z_flat = torch.full_like(x_flat, Z_VALUE)

    fig, axes = plt.subplots(
        len(TIME_POINTS),
        3,
        figsize=(16, 5 * len(TIME_POINTS)),
    )

    metrics = {}

    for row, tau in enumerate(TIME_POINTS):

        t_flat = torch.full_like(x_flat, tau)

        points = torch.stack(
            [x_flat, y_flat, z_flat, t_flat],
            dim=1,
        ).to(device)

        with torch.no_grad():
            predictions = model(points).cpu().reshape(
                GRID_SIZE, GRID_SIZE
            )

            reference = analytical_solution(
                points.cpu(),
                diffusion,
            ).reshape(GRID_SIZE, GRID_SIZE)

        errors = torch.abs(predictions - reference)

        mae = torch.mean(errors).item()
        rmse = torch.sqrt(torch.mean(errors ** 2)).item()
        max_error = torch.max(errors).item()

        metrics[str(tau)] = {
            "mae": mae,
            "rmse": rmse,
            "max_absolute_error": max_error,
        }

        # Analytical reference.
        image1 = axes[row, 0].contourf(
            X.numpy(),
            Y.numpy(),
            reference.numpy(),
            levels=30,
        )
        axes[row, 0].set_title(f"Analytical Solution (tau={tau})")
        fig.colorbar(image1, ax=axes[row, 0])

        # PINN prediction.
        image2 = axes[row, 1].contourf(
            X.numpy(),
            Y.numpy(),
            predictions.numpy(),
            levels=30,
        )
        axes[row, 1].set_title(f"PINN Prediction (tau={tau})")
        fig.colorbar(image2, ax=axes[row, 1])

        # Absolute error.
        image3 = axes[row, 2].contourf(
            X.numpy(),
            Y.numpy(),
            errors.numpy(),
            levels=30,
        )
        axes[row, 2].set_title(f"Absolute Error (tau={tau})")
        fig.colorbar(image3, ax=axes[row, 2])

        for ax in axes[row]:
            ax.set_xlabel("X")
            ax.set_ylabel("Y")

        print(
            f"tau={tau}: MAE={mae:.6f}, "
            f"RMSE={rmse:.6f}, Max Error={max_error:.6f}"
        )

    fig.suptitle(
        "AeroTwin: Analytical vs PINN Temperature Distribution",
        fontsize=15,
    )

    plt.tight_layout()

    plot_path = OUTPUT_DIR / "prediction_comparison.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    metrics_path = OUTPUT_DIR / "prediction_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\n========== PREDICTION VISUALIZATION COMPLETED ==========")
    print("Plot saved:", plot_path)
    print("Metrics saved:", metrics_path)


if __name__ == "__main__":
    main()
