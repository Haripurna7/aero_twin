import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch


ROOT = Path(__file__).resolve().parents[1]

HISTORY_PATH = ROOT / "results" / "models" / "baseline" / "training_history.pt"
SUMMARY_PATH = ROOT / "results" / "evaluations" / "baseline" / "training_summary.json"
OUTPUT_DIR = ROOT / "results" / "plots"


def main():
    if not HISTORY_PATH.exists():
        raise FileNotFoundError(f"History not found: {HISTORY_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    history = torch.load(
        HISTORY_PATH,
        map_location="cpu",
        weights_only=True,
    )

    with open(SUMMARY_PATH, "r", encoding="utf-8") as file:
        summary = json.load(file)

    epochs = range(1, len(history["total_loss"]) + 1)

    # Plot 1: Overall and validation loss
    plt.figure(figsize=(10, 6))

    plt.plot(epochs, history["total_loss"], label="Total Loss")
    plt.plot(epochs, history["data_loss"], label="Data Loss")
    plt.plot(epochs, history["validation_loss"], label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("AeroTwin PINN Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "training_validation_loss.png",
        dpi=300,
    )
    plt.close()

    # Plot 2: Physics loss components
    plt.figure(figsize=(10, 6))

    plt.plot(epochs, history["pde_loss"], label="PDE Loss")
    plt.plot(epochs, history["initial_loss"], label="Initial Condition Loss")
    plt.plot(epochs, history["boundary_loss"], label="Boundary Condition Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("AeroTwin Physics Constraint Losses")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "physics_constraint_losses.png",
        dpi=300,
    )
    plt.close()

    print("========== TRAINING PLOTS GENERATED ==========")
    print("Epochs:", len(history["total_loss"]))
    print("Final validation loss:", summary["final_validation_loss"])
    print("Plots saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()