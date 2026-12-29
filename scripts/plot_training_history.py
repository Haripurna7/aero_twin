import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.io_utils import ensure_paths_available, save_figure_exclusive


def _reject_json_constant(value):
    raise ValueError(f"Non-finite JSON value is not allowed: {value}")


ROOT = Path(__file__).resolve().parents[1]

HISTORY_PATH = ROOT / "results" / "models" / "baseline" / "training_history.pt"
SUMMARY_PATH = ROOT / "results" / "models" / "baseline" / "training_summary.json"
OUTPUT_DIR = ROOT / "results" / "plots"


def main():
    if not HISTORY_PATH.exists():
        raise FileNotFoundError(f"History not found: {HISTORY_PATH}")

    output_paths = (
        OUTPUT_DIR / "training_validation_loss.png",
        OUTPUT_DIR / "physics_constraint_losses.png",
    )
    ensure_paths_available(output_paths)

    history = torch.load(
        HISTORY_PATH,
        map_location="cpu",
        weights_only=True,
    )

    with open(SUMMARY_PATH, "r", encoding="utf-8") as file:
        summary = json.load(file, parse_constant=_reject_json_constant)
    if not isinstance(summary, dict):
        raise ValueError("Training summary must be a JSON object.")
    final_validation_loss = summary.get("final_validation_loss")
    if (
        isinstance(final_validation_loss, bool)
        or not isinstance(final_validation_loss, (int, float))
        or not math.isfinite(final_validation_loss)
    ):
        raise ValueError("final_validation_loss must be finite.")

    history_keys = (
        "total_loss",
        "data_loss",
        "validation_loss",
        "pde_loss",
        "initial_loss",
        "boundary_loss",
    )
    for key in history_keys:
        values = history.get(key)
        if not isinstance(values, list) or not values:
            raise ValueError(f"Training history is missing '{key}'.")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values
        ):
            raise ValueError(f"Training history '{key}' contains non-finite values.")
    if len({len(history[key]) for key in history_keys}) != 1:
        raise ValueError("Training history entries have inconsistent lengths.")

    optimization_steps = range(1, len(history["total_loss"]) + 1)

    # Plot 1: Overall and validation loss
    plt.figure(figsize=(10, 6))

    plt.plot(optimization_steps, history["total_loss"], label="Total Loss")
    plt.plot(optimization_steps, history["data_loss"], label="Data Loss")
    plt.plot(
        optimization_steps,
        history["validation_loss"],
        label="Validation Loss",
    )

    plt.xlabel("Optimizer update")
    plt.ylabel("Loss")
    plt.title("AeroTwin PINN Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    save_figure_exclusive(
        plt.gcf(),
        output_paths[0],
        dpi=300,
    )
    plt.close()

    # Plot 2: Physics loss components
    plt.figure(figsize=(10, 6))

    plt.plot(optimization_steps, history["pde_loss"], label="PDE Loss")
    plt.plot(
        optimization_steps,
        history["initial_loss"],
        label="Initial Condition Loss",
    )
    plt.plot(
        optimization_steps,
        history["boundary_loss"],
        label="Boundary Condition Loss",
    )

    plt.xlabel("Optimizer update")
    plt.ylabel("Loss")
    plt.title("AeroTwin Physics Constraint Losses")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    save_figure_exclusive(
        plt.gcf(),
        output_paths[1],
        dpi=300,
    )
    plt.close()

    print("========== TRAINING PLOTS GENERATED ==========")
    print("Optimizer updates:", len(history["total_loss"]))
    print("Final validation loss:", summary["final_validation_loss"])
    print("Plots saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()