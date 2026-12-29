import json

import matplotlib
matplotlib.use("Agg")

import torch

from scripts import plot_error_analysis
from src.data.data_generator import generate_analytical_dataset
from src.evaluation.spatial_analysis import evaluate_spatial_regions
from src.evaluation.time_analysis import evaluate_time_slices
from src.io_utils import save_json_exclusive
from src.models.checkpoint import load_checkpoint, save_checkpoint
from src.models.pinn_model import PINN
from src.physics.heat_equation import HeatEquation
from src.training.trainer import train_pinn


def test_cpu_baseline_and_adaptive_backend_workflow(
    tmp_path,
    monkeypatch,
):
    points, targets = generate_analytical_dataset(30, seed=123)
    test_points, test_targets = generate_analytical_dataset(12, seed=456)
    physics = HeatEquation()
    model_metrics = {}

    for model_name, adaptive in (
        ("baseline", False),
        ("experiment_C_adaptive", True),
    ):
        model, history = train_pinn(
            points,
            targets,
            epochs=1,
            learning_rate=0.001,
            batch_size=8,
            n_pde=8,
            n_initial=6,
            n_boundary=6,
            seed=123,
            device="cpu",
            adaptive_pde_sampling=adaptive,
            n_pde_candidates=12,
            adaptive_fraction=0.75,
        )
        assert len(history["validation_loss"]) == 1

        checkpoint = (
            tmp_path / "models" / model_name / "pinn_model.pth"
        )
        save_checkpoint(model, checkpoint)
        restored = load_checkpoint(PINN(), checkpoint, "cpu")
        restored.eval()
        with torch.no_grad():
            predictions = restored(test_points)
        assert predictions.shape == test_targets.shape
        assert torch.isfinite(predictions).all()

        time_result = evaluate_time_slices(
            restored,
            physics.diffusion,
            [0.0, 0.5, 1.0],
            n_spatial_samples=8,
            seed=321,
            device="cpu",
        )
        spatial_result = evaluate_spatial_regions(
            restored,
            physics.diffusion,
            [0.5],
            regions_per_axis=1,
            samples_per_region=8,
            seed=321,
            device="cpu",
        )
        model_metrics[model_name] = {
            "time": time_result,
            "spatial": spatial_result,
        }

    temporal_data = {"models": {}}
    spatial_data = {
        "regions_per_axis": 1,
        "time_points": [0.5],
        "models": {},
    }
    for model_name in ("baseline", "experiment_C_adaptive"):
        temporal_data["models"][model_name] = model_metrics[model_name]["time"]
        spatial_data["models"][model_name] = model_metrics[model_name]["spatial"]

    output_dir = tmp_path / "plots"
    monkeypatch.setattr(plot_error_analysis, "OUTPUT_DIR", output_dir)
    plot_error_analysis.plot_time_comparison(temporal_data)
    plot_error_analysis.plot_spatial_heatmaps(spatial_data)
    plot_error_analysis.plot_worst_region_comparison(spatial_data)

    assert (output_dir / "time_error_comparison.png").is_file()
    assert (output_dir / "spatial_mae_heatmap_tau_0.5.png").is_file()
    assert (output_dir / "worst_region_error_comparison.png").is_file()

    result_path = tmp_path / "workflow.json"
    save_json_exclusive(model_metrics, result_path)
    saved = json.loads(result_path.read_text(encoding="utf-8"))
    assert set(saved) == {"baseline", "experiment_C_adaptive"}
    assert len(saved["baseline"]["time"]["time_slices"]) == 3
