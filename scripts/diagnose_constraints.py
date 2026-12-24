import sys
import json
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import pinn_model
from src.physics.heat_equation import HeatEquation


MODEL_PATH = ROOT / "results" / "models" / "baseline" / "pinn_model.pth"
OUTPUT_PATH = ROOT / "results" / "evaluations" / "baseline" / "constraint_diagnostics.json"

GRID_SIZE = 30
PDE_SAMPLE_SIZE = 5000
PDE_SAMPLE_SEED = 2026


def calculate_error(predictions, targets):
    errors = predictions - targets

    return {
        "mae": torch.mean(torch.abs(errors)).item(),
        "rmse": torch.sqrt(torch.mean(errors ** 2)).item(),
        "max_absolute_error": torch.max(torch.abs(errors)).item(),
    }


def sample_interior_points(n_points, device, seed):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    return torch.rand(
        (n_points, 4),
        generator=generator,
        device=device,
    )


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    physics = HeatEquation()

    results = {}

    # 1. Initial condition: tau = 0
    axis = torch.linspace(0, 1, GRID_SIZE)
    X, Y, Z = torch.meshgrid(axis, axis, axis, indexing="ij")

    x = X.reshape(-1)
    y = Y.reshape(-1)
    z = Z.reshape(-1)

    tau = torch.zeros_like(x)

    initial_points = torch.stack(
        [x, y, z, tau],
        dim=1,
    ).to(device)

    initial_targets = (
        torch.sin(torch.pi * x)
        * torch.sin(torch.pi * y)
        * torch.sin(torch.pi * z)
    ).unsqueeze(1).to(device)

    with torch.no_grad():
        initial_predictions = model(initial_points)

    results["initial_condition"] = calculate_error(
        initial_predictions,
        initial_targets,
    )

    # 2. Evaluate all six boundary faces at tau = 0.
    boundary_faces = {
        "x_zero": torch.stack(
            [torch.zeros_like(x), y, z, torch.zeros_like(x)], dim=1
        ),
        "x_one": torch.stack(
            [torch.ones_like(x), y, z, torch.zeros_like(x)], dim=1
        ),
        "y_zero": torch.stack(
            [x, torch.zeros_like(y), z, torch.zeros_like(x)], dim=1
        ),
        "y_one": torch.stack(
            [x, torch.ones_like(y), z, torch.zeros_like(x)], dim=1
        ),
        "z_zero": torch.stack(
            [x, y, torch.zeros_like(z), torch.zeros_like(x)], dim=1
        ),
        "z_one": torch.stack(
            [x, y, torch.ones_like(z), torch.zeros_like(x)], dim=1
        ),
    }

    with torch.no_grad():
        for face_name, points in boundary_faces.items():
            points = points.to(device)
            predictions = model(points)
            targets = torch.zeros_like(predictions)

            results[face_name] = calculate_error(
                predictions,
                targets,
            )

    # 3. Evaluate PDE residual at reproducible interior points.
    pde_points = sample_interior_points(
        PDE_SAMPLE_SIZE,
        device,
        PDE_SAMPLE_SEED,
    )

    # Gradients must remain enabled for the second-order PDE derivatives.
    with torch.enable_grad():
        pde_residual = physics.residual(model, pde_points)

    if not torch.isfinite(pde_residual).all():
        raise ValueError("Non-finite values found in PDE residual.")

    pde_targets = torch.zeros_like(pde_residual)

    results["pde_residual"] = calculate_error(
        pde_residual.detach(),
        pde_targets,
    )

    results["pde_residual"]["sample_count"] = PDE_SAMPLE_SIZE
    results["pde_residual"]["random_seed"] = PDE_SAMPLE_SEED

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, allow_nan=False)

    print("========== AEROTWIN CONSTRAINT DIAGNOSTICS ==========")

    for name, metrics in results.items():
        print(f"\n{name}")

        for metric, value in metrics.items():
            if isinstance(value, (int, float)):
                print(f"  {metric}: {value:.6f}")
            else:
                print(f"  {metric}: {value}")

    print("\nSaved diagnostics:", OUTPUT_PATH)


if __name__ == "__main__":
    main()