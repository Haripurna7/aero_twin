
import sys
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.trainer import train_pinn
from src.data.data_generator import load_dataset
from src.io_utils import ensure_paths_available, save_json_exclusive, save_torch_exclusive
from src.models.checkpoint import save_checkpoint


DATASET_PATH = ROOT / "results" / "datasets" / "thermal_dataset.pt"
OUTPUT_DIR = ROOT / "results" / "models" / "baseline"


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    points, temperatures = load_dataset(DATASET_PATH, map_location="cpu")
    model_path = OUTPUT_DIR / "pinn_model.pth"
    history_path = OUTPUT_DIR / "training_history.pt"
    metrics_path = OUTPUT_DIR / "training_summary.json"
    ensure_paths_available((model_path, history_path, metrics_path))

    print("========== AEROTWIN BASELINE TRAINING ==========")
    print("Training unit: one sampled minibatch optimizer update per step.")
    print("Dataset samples:", len(points))
    print("Input shape:", tuple(points.shape))
    print("Target shape:", tuple(temperatures.shape))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training device:", device)

    model, history = train_pinn(
        points=points,
        temperatures=temperatures,
        epochs=500,
        learning_rate=0.001,
        batch_size=256,
        n_pde=256,
        n_initial=128,
        n_boundary=128,
        validation_fraction=0.2,
        seed=42,
        device=device,
    )

    save_checkpoint(model, model_path)
    save_torch_exclusive(history, history_path)

    summary = {
        "epochs": 500,
        "optimization_steps": len(history["total_loss"]),
        "updates_per_epoch": 1,
        "training_step_semantics": (
            "Each configured epoch performs one optimizer update using a "
            "random minibatch sampled with replacement; it is not a full "
            "pass over the training split."
        ),
        "dataset_samples": len(points),
        "training_samples": int(len(points) * 0.8),
        "validation_samples": len(points) - int(len(points) * 0.8),
        "seed": 42,
        "device": device,
        "final_total_loss": history["total_loss"][-1],
        "final_data_loss": history["data_loss"][-1],
        "final_pde_loss": history["pde_loss"][-1],
        "final_initial_loss": history["initial_loss"][-1],
        "final_boundary_loss": history["boundary_loss"][-1],
        "final_validation_loss": history["validation_loss"][-1],
    }

    save_json_exclusive(summary, metrics_path)

    print("\n========== TRAINING COMPLETED ==========")
    print(json.dumps(summary, indent=4))
    print("\nSaved model:", model_path)
    print("Saved history:", history_path)
    print("Saved summary:", metrics_path)


if __name__ == "__main__":
    main()
