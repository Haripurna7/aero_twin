
import sys
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.trainer import train_pinn


DATASET_PATH = ROOT / "results" / "datasets" / "thermal_dataset.pt"
OUTPUT_DIR = ROOT / "results" / "models" / "baseline"


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = torch.load(
        DATASET_PATH,
        map_location="cpu",
        weights_only=True,
    )

    points = dataset["points"]
    temperatures = dataset["temperatures"]

    print("========== AEROTWIN BASELINE TRAINING ==========")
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

    model_path = OUTPUT_DIR / "pinn_model.pth"
    history_path = OUTPUT_DIR / "training_history.pt"
    metrics_path = OUTPUT_DIR / "training_summary.json"

    torch.save(model.state_dict(), model_path)

    torch.save(history, history_path)

    summary = {
        "epochs": 500,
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

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== TRAINING COMPLETED ==========")
    print(json.dumps(summary, indent=4))
    print("\nSaved model:", model_path)
    print("Saved history:", history_path)
    print("Saved summary:", metrics_path)


if __name__ == "__main__":
    main()
