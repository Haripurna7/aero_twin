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
from src.models.checkpoint import load_checkpoint
from src.io_utils import ensure_paths_available, save_json_exclusive


MODEL_PATH = ROOT / "results" / "models" / "baseline" / "pinn_model.pth"
OUTPUT_PATH = ROOT / "results" / "evaluations" / "baseline" / "evaluation_metrics.json"
EVALUATION_SAMPLES = 5000
EVALUATION_SEED = 2026
TRAINING_SEED = 42


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    ensure_paths_available((OUTPUT_PATH,))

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

    model = load_checkpoint(model_classes[0](), MODEL_PATH, device)
    model.eval()

    diffusion = HeatEquation().diffusion

    # Independent evaluation dataset: separate seed from training.
    test_points, analytical_targets = generate_analytical_dataset(
        n_samples=EVALUATION_SAMPLES,
        diffusion=diffusion,
        seed=EVALUATION_SEED,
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
        "evaluation_seed": EVALUATION_SEED,
        "training_seed": TRAINING_SEED,
        "device": str(device),
        "reference": "Analytical heat-equation solution",
        "metrics": metrics,
    }

    save_json_exclusive(results, OUTPUT_PATH)

    print("========== AEROTWIN MODEL EVALUATION ==========")
    print(json.dumps(results, indent=4))
    print("\nSaved evaluation metrics:", OUTPUT_PATH)


if __name__ == "__main__":
    main()