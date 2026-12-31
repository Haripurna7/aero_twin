import json

import pytest
import torch

from scripts.export_dashboard_artifacts import (
    DEFAULT_DIFFUSION,
    build_dataset_metadata,
    build_training_history,
    export_dashboard_artifacts,
)
from src.data.data_generator import generate_analytical_dataset


def _write_inputs(tmp_path, *, epochs=3):
    points, temperatures = generate_analytical_dataset(
        6,
        diffusion=DEFAULT_DIFFUSION,
        seed=42,
    )
    dataset_path = tmp_path / "source_dataset.pt"
    history_path = tmp_path / "source_history.pt"
    summary_path = tmp_path / "training_summary.json"
    torch.save({"points": points, "temperatures": temperatures}, dataset_path)

    history = {
        "total_loss": [0.8, 0.4, 0.2],
        "data_loss": [0.4, 0.2, 0.1],
        "pde_loss": [0.2, 0.1, 0.05],
        "initial_loss": [0.1, 0.05, 0.025],
        "boundary_loss": [0.08, 0.04, 0.02],
        "validation_loss": [0.5, 0.3, 0.15],
    }
    torch.save(history, history_path)
    summary = {
        "dataset_samples": 6,
        "training_samples": 5,
        "validation_samples": 1,
        "seed": 2026,
        "epochs": epochs,
        "final_total_loss": history["total_loss"][-1],
        "final_data_loss": history["data_loss"][-1],
        "final_pde_loss": history["pde_loss"][-1],
        "final_initial_loss": history["initial_loss"][-1],
        "final_boundary_loss": history["boundary_loss"][-1],
        "final_validation_loss": history["validation_loss"][-1],
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    return dataset_path, history_path, summary_path, history


def test_dataset_metadata_uses_verified_tensor_dimensions_and_generation(
    tmp_path,
):
    dataset_path, _, summary_path, _ = _write_inputs(tmp_path)
    original = torch.load(dataset_path, map_location="cpu", weights_only=True)

    metadata = build_dataset_metadata(dataset_path, summary_path)

    assert metadata["sample_count"] == 6
    assert metadata["training_samples"] == 5
    assert metadata["validation_samples"] == 1
    assert metadata["inputs"]["variable_names"] == ["X", "Y", "Z", "tau"]
    assert metadata["inputs"]["shape"] == [6, 4]
    assert metadata["target"]["shape"] == [6, 1]
    assert metadata["generation"] == {
        "random_seed": 42,
        "diffusion": DEFAULT_DIFFUSION,
        "sampling": "Uniform torch.rand samples over [0, 1]^4.",
        "settings_verified": True,
    }
    unchanged = torch.load(dataset_path, map_location="cpu", weights_only=True)
    assert torch.equal(original["points"], unchanged["points"])
    assert torch.equal(original["temperatures"], unchanged["temperatures"])


def test_training_export_preserves_each_loss_at_its_update(tmp_path):
    _, history_path, summary_path, history = _write_inputs(tmp_path)

    artifact = build_training_history(history_path, summary_path)

    assert artifact["training"]["optimizer_updates"] == 3
    assert artifact["training"]["updates_per_configured_epoch"] == 1
    assert [row["update"] for row in artifact["loss_history"]] == [1, 2, 3]
    assert artifact["loss_history"][1] == {
        "update": 2,
        "total_loss": history["total_loss"][1],
        "data_loss": history["data_loss"][1],
        "pde_loss": history["pde_loss"][1],
        "initial_condition_loss": history["initial_loss"][1],
        "boundary_condition_loss": history["boundary_loss"][1],
        "validation_loss": history["validation_loss"][1],
    }


def test_export_writes_both_json_files_and_refuses_existing_directory(tmp_path):
    dataset_path, history_path, summary_path, _ = _write_inputs(tmp_path)
    output_directory = tmp_path / "new-dashboard-artifacts"

    outputs = export_dashboard_artifacts(
        dataset_path,
        history_path,
        summary_path,
        output_directory,
    )

    assert [path.name for path in outputs] == [
        "dataset_metadata.json",
        "training_history.json",
    ]
    assert all(path.is_file() for path in outputs)
    assert json.loads(outputs[0].read_text(encoding="utf-8"))["sample_count"] == 6
    assert len(
        json.loads(outputs[1].read_text(encoding="utf-8"))["loss_history"]
    ) == 3
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        export_dashboard_artifacts(
            dataset_path,
            history_path,
            summary_path,
            output_directory,
        )


def test_export_rejects_mismatched_training_split_counts(tmp_path):
    dataset_path, _, summary_path, _ = _write_inputs(tmp_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["training_samples"] = 4
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="split counts are inconsistent"):
        build_dataset_metadata(dataset_path, summary_path)


def test_export_rejects_non_finite_loss_history(tmp_path):
    _, history_path, summary_path, _ = _write_inputs(tmp_path)
    history = torch.load(history_path, map_location="cpu", weights_only=True)
    history["pde_loss"][1] = float("nan")
    torch.save(history, history_path)

    with pytest.raises(ValueError, match="invalid value"):
        build_training_history(history_path, summary_path)
