import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.data_generator import generate_analytical_dataset, load_dataset
from src.io_utils import save_json_exclusive, staged_output_directory


DATASET_PATH = ROOT / "results" / "datasets" / "thermal_dataset.pt"
TRAINING_HISTORY_PATH = (
    ROOT / "results" / "models" / "baseline" / "training_history.pt"
)
TRAINING_SUMMARY_PATH = (
    ROOT / "results" / "evaluations" / "baseline" / "training_summary.json"
)
OUTPUT_DIRECTORY = ROOT / "results" / "dashboard"
DEFAULT_DATASET_SEED = 42
DEFAULT_DIFFUSION = 0.0030232183166720413

HISTORY_KEYS = (
    "total_loss",
    "data_loss",
    "pde_loss",
    "initial_loss",
    "boundary_loss",
    "validation_loss",
)


def _read_summary(path):
    with Path(path).open(encoding="utf-8") as file:
        summary = json.load(file)
    if not isinstance(summary, dict):
        raise ValueError(f"Training summary must be an object: {path}")
    return summary


def _positive_integer(summary, key, path):
    value = summary.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Training summary has an invalid {key}: {path}")
    return value


def _non_negative_integer(summary, key, path):
    value = summary.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Training summary has an invalid {key}: {path}")
    return value


def _verified_default_generation(points, temperatures):
    generated_points, generated_temperatures = generate_analytical_dataset(
        n_samples=points.shape[0],
        diffusion=DEFAULT_DIFFUSION,
        seed=DEFAULT_DATASET_SEED,
        dtype=points.dtype,
    )
    matches = torch.equal(points, generated_points) and torch.equal(
        temperatures,
        generated_temperatures,
    )
    if not matches:
        return {
            "random_seed": None,
            "diffusion": None,
            "sampling": None,
            "settings_verified": False,
        }
    return {
        "random_seed": DEFAULT_DATASET_SEED,
        "diffusion": DEFAULT_DIFFUSION,
        "sampling": "Uniform torch.rand samples over [0, 1]^4.",
        "settings_verified": True,
    }


def build_dataset_metadata(dataset_path, training_summary_path):
    dataset_path = Path(dataset_path)
    points, temperatures = load_dataset(dataset_path, map_location="cpu")
    summary = _read_summary(training_summary_path)

    sample_count = points.shape[0]
    training_samples = _positive_integer(
        summary,
        "training_samples",
        training_summary_path,
    )
    validation_samples = _positive_integer(
        summary,
        "validation_samples",
        training_summary_path,
    )
    if (
        _positive_integer(summary, "dataset_samples", training_summary_path)
        != sample_count
        or training_samples + validation_samples != sample_count
    ):
        raise ValueError(
            "Dataset and baseline training split counts are inconsistent."
        )

    generation = _verified_default_generation(points, temperatures)
    return {
        "project": "AeroTwin",
        "source_file": dataset_path.name,
        "sample_count": sample_count,
        "training_samples": training_samples,
        "validation_samples": validation_samples,
        "training_random_seed": _non_negative_integer(
            summary,
            "seed",
            training_summary_path,
        ),
        "inputs": {
            "variable_names": ["X", "Y", "Z", "tau"],
            "dimension": points.shape[1],
            "shape": list(points.shape),
            "dtype": str(points.dtype),
            "observed_minimum": float(points.min().item()),
            "observed_maximum": float(points.max().item()),
            "coordinate_domain": [0.0, 1.0],
        },
        "target": {
            "name": "u",
            "description": (
                "Normalized dimensionless temperature from the analytical "
                "3D transient heat-conduction solution."
            ),
            "dimension": temperatures.shape[1],
            "shape": list(temperatures.shape),
            "dtype": str(temperatures.dtype),
            "observed_minimum": float(temperatures.min().item()),
            "observed_maximum": float(temperatures.max().item()),
        },
        "generation": generation,
    }


def _load_history(history_path):
    history = torch.load(
        history_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(history, dict):
        raise ValueError(f"Training history must be a dictionary: {history_path}")

    missing_keys = [key for key in HISTORY_KEYS if key not in history]
    if missing_keys:
        raise ValueError(
            "Training history is missing required series: "
            + ", ".join(missing_keys)
        )

    series = {}
    lengths = set()
    for key in HISTORY_KEYS:
        values = history[key]
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError(
                f"Training history '{key}' must be a non-empty sequence."
            )
        converted = []
        for update, value in enumerate(values, start=1):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Training history '{key}' has an invalid value "
                    f"at update {update}."
                )
            converted.append(float(value))
        series[key] = converted
        lengths.add(len(converted))

    if len(lengths) != 1:
        raise ValueError("Training history series have inconsistent lengths.")
    return series


def build_training_history(history_path, training_summary_path):
    summary = _read_summary(training_summary_path)
    series = _load_history(history_path)
    updates = len(series["total_loss"])
    configured_epochs = _positive_integer(
        summary,
        "epochs",
        training_summary_path,
    )
    if updates != configured_epochs:
        raise ValueError(
            "Training history update count does not match configured epochs."
        )

    summary_fields = {
        "total_loss": "final_total_loss",
        "data_loss": "final_data_loss",
        "pde_loss": "final_pde_loss",
        "initial_loss": "final_initial_loss",
        "boundary_loss": "final_boundary_loss",
        "validation_loss": "final_validation_loss",
    }
    for history_key, summary_key in summary_fields.items():
        if summary_key in summary and series[history_key][-1] != float(
            summary[summary_key]
        ):
            raise ValueError(
                f"Final {history_key} does not match the baseline summary."
            )

    loss_history = []
    for index in range(updates):
        loss_history.append(
            {
                "update": index + 1,
                "total_loss": series["total_loss"][index],
                "data_loss": series["data_loss"][index],
                "pde_loss": series["pde_loss"][index],
                "initial_condition_loss": series["initial_loss"][index],
                "boundary_condition_loss": series["boundary_loss"][index],
                "validation_loss": series["validation_loss"][index],
            }
        )

    return {
        "project": "AeroTwin",
        "source_file": Path(history_path).name,
        "training": {
            "configured_epochs": configured_epochs,
            "optimizer_updates": updates,
            "updates_per_configured_epoch": 1,
            "training_samples": _positive_integer(
                summary,
                "training_samples",
                training_summary_path,
            ),
            "validation_samples": _positive_integer(
                summary,
                "validation_samples",
                training_summary_path,
            ),
            "training_random_seed": _non_negative_integer(
                summary,
                "seed",
                training_summary_path,
            ),
            "step_semantics": (
                "Each configured epoch records one optimizer update using a "
                "random minibatch sampled with replacement; it is not a full "
                "pass over the training split."
            ),
        },
        "loss_history": loss_history,
    }


def export_dashboard_artifacts(
    dataset_path=DATASET_PATH,
    history_path=TRAINING_HISTORY_PATH,
    training_summary_path=TRAINING_SUMMARY_PATH,
    output_directory=OUTPUT_DIRECTORY,
):
    dataset_metadata = build_dataset_metadata(
        dataset_path,
        training_summary_path,
    )
    training_history = build_training_history(
        history_path,
        training_summary_path,
    )

    with staged_output_directory(output_directory) as staged_directory:
        dataset_output = save_json_exclusive(
            dataset_metadata,
            staged_directory / "dataset_metadata.json",
        )
        history_output = save_json_exclusive(
            training_history,
            staged_directory / "training_history.json",
        )

    return (
        Path(output_directory) / dataset_output.name,
        Path(output_directory) / history_output.name,
    )


def main():
    dataset_output, history_output = export_dashboard_artifacts()
    print("Saved dataset metadata:", dataset_output)
    print("Saved baseline training history:", history_output)


if __name__ == "__main__":
    main()
