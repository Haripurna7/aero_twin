import sys
import json
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.data_generator import generate_analytical_dataset
from src.evaluation.metrics import calculate_metrics
from src.physics.heat_equation import HeatEquation
from src.models import pinn_model


MODEL_PATH = ROOT / "results" / "models" / "baseline" / "pinn_model.pth"
OUTPUT_PATH = ROOT / "results" / "evaluations" / "baseline" / "evaluation_metrics.json"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Find the PINN model class defined in pinn_model.py.
    model_classes = [
        value
        for value in vars(pinn_model).values()
        if isinstance(value, type)
        and issubclass(value, nn.Module)
        and value is not nn.Module
    ]

    if len(model_classes) != 1:
        raise RuntimeError(
            "Expected exactly one neural network class in "
            "src/models/pinn_model.py"
        )

    model = model_classes[0]().to(device)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    diffusion = HeatEquation().diffusion

    # Independent evaluation dataset: separate seed from training.
    test_points, analytical_targets = generate_analytical_dataset(
        n_samples=5000,
        diffusion=diffusion,
        seed=2026,
    )

    test_points = test_points.to(device)
    analytical_targets = analytical_targets.to(device)

    with torch.no_grad():
        predictions = model(test_points)

    metrics = calculate_metrics(
        predictions=predictions,
        targets=analytical_targets,
    )

    results = {
        "evaluation_samples": len(test_points),
        "evaluation_seed": 2026,
        "training_seed": 42,
        "device": str(device),
        "reference": "Analytical heat-equation solution",
        "metrics": metrics,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("========== AEROTWIN MODEL EVALUATION ==========")
    print(json.dumps(results, indent=4))
    print("\nSaved evaluation metrics:", OUTPUT_PATH)


if __name__ == "__main__":
    main()