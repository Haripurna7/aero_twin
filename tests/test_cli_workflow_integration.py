import json

import pytest
import torch

from scripts import analyze_prediction_error_distribution
from scripts import analyze_robustness
from scripts import compare_models
from scripts import evaluate_baseline
from scripts import evaluate_robustness
from scripts import generate_experiment_report
from scripts import train_baseline
from src.data.data_generator import (
    generate_analytical_dataset,
    load_dataset,
    save_dataset,
)
from src.models.pinn_model import PINN
from src.training.trainer import train_pinn


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _model_summary(name, dataset_samples):
    losses = {
        "total": 0.1,
        "data": 0.02,
        "pde": 0.03,
        "initial": 0.02,
        "boundary": 0.02,
        "validation": 0.01,
    }
    if name == "experiment_C_adaptive":
        return {
            "epochs": 1,
            "dataset_samples": dataset_samples,
            "training_seed": 42,
            "configuration": {
                "lambda_pde": 1.0,
                "lambda_ic": 1.0,
                "lambda_bc": 1.0,
                "n_pde_candidates": 1024,
                "adaptive_fraction": 0.75,
            },
            "final_training_losses": losses,
        }
    return {
        "epochs": 1,
        "dataset_samples": dataset_samples,
        "training_seed": 42,
        "loss_weights": {
            "pde": 1.0,
            "initial": 1.0,
            "boundary": 1.0,
        },
        "final_total_loss": losses["total"],
        "final_data_loss": losses["data"],
        "final_pde_loss": losses["pde"],
        "final_initial_loss": losses["initial"],
        "final_boundary_loss": losses["boundary"],
        "final_validation_loss": losses["validation"],
    }


def test_main_cli_workflows_consume_fresh_artifacts(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    dataset_path = results_dir / "datasets" / "thermal_dataset.pt"
    points, targets = generate_analytical_dataset(12, seed=31)
    save_dataset(points, targets, dataset_path)
    loaded_points, loaded_targets = load_dataset(dataset_path)
    assert torch.equal(points, loaded_points)
    assert torch.equal(targets, loaded_targets)

    baseline_dir = results_dir / "models" / "baseline"
    monkeypatch.setattr(train_baseline, "DATASET_PATH", dataset_path)
    monkeypatch.setattr(train_baseline, "OUTPUT_DIR", baseline_dir)
    monkeypatch.setattr(train_baseline, "EPOCHS", 1)
    monkeypatch.setattr(train_baseline, "BATCH_SIZE", 6)
    monkeypatch.setattr(train_baseline, "N_PDE", 4)
    monkeypatch.setattr(train_baseline, "N_INITIAL", 4)
    monkeypatch.setattr(train_baseline, "N_BOUNDARY", 4)
    monkeypatch.setattr(train_baseline, "VALIDATION_FRACTION", 0.25)
    train_baseline.main()

    checkpoint_path = baseline_dir / "pinn_model.pth"
    history_path = baseline_dir / "training_history.pt"
    summary_path = baseline_dir / "training_summary.json"
    assert checkpoint_path.is_file()
    assert history_path.is_file()
    assert summary_path.is_file()
    baseline_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert baseline_summary["optimization_steps"] == 1
    assert baseline_summary["training_samples"] == 9
    assert baseline_summary["validation_samples"] == 3

    baseline_evaluation_path = (
        results_dir / "evaluations" / "baseline" / "evaluation_metrics.json"
    )
    monkeypatch.setattr(evaluate_baseline, "MODEL_PATH", checkpoint_path)
    monkeypatch.setattr(
        evaluate_baseline,
        "OUTPUT_PATH",
        baseline_evaluation_path,
    )
    monkeypatch.setattr(evaluate_baseline, "EVALUATION_SAMPLES", 12)
    evaluate_baseline.main()
    baseline_evaluation = json.loads(
        baseline_evaluation_path.read_text(encoding="utf-8")
    )
    assert baseline_evaluation["evaluation_samples"] == 12
    assert set(baseline_evaluation["metrics"]) == {
        "mae",
        "rmse",
        "max_absolute_error",
        "relative_l2_error",
    }

    experiment_names = (
        "experiment_A",
        "experiment_B",
        "experiment_C_adaptive",
    )
    model_configs = {
        "baseline": {
            "model_path": checkpoint_path,
            "summary_path": summary_path,
        }
    }
    for name in experiment_names:
        experiment_dir = results_dir / "experiments" / name
        experiment_dir.mkdir(parents=True)
        experiment_checkpoint = experiment_dir / "pinn_model.pth"
        experiment_checkpoint.write_bytes(checkpoint_path.read_bytes())
        experiment_summary = experiment_dir / "experiment_summary.json"
        _write_json(
            experiment_summary,
            _model_summary(name, len(points)),
        )
        model_configs[name] = {
            "model_path": experiment_checkpoint,
            "summary_path": experiment_summary,
        }

    comparison_dir = results_dir / "evaluations"
    plots_dir = results_dir / "plots"
    monkeypatch.setattr(compare_models, "MODEL_CONFIGS", model_configs)
    monkeypatch.setattr(compare_models, "OUTPUT_DIR", comparison_dir)
    monkeypatch.setattr(compare_models, "PLOT_DIR", plots_dir)
    monkeypatch.setattr(compare_models, "EVALUATION_SAMPLES", 12)
    monkeypatch.setattr(compare_models, "GRID_SIZE", 3)
    monkeypatch.setattr(compare_models, "BOUNDARY_TIMES", [0.0, 0.5])
    compare_models.main()

    comparison_path = comparison_dir / "model_comparison.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    assert [model["model"] for model in comparison["models"]] == [
        "baseline",
        "experiment_A",
        "experiment_B",
        "experiment_C_adaptive",
    ]
    assert (plots_dir / "model_comparison_mae_rmse.png").is_file()
    assert (plots_dir / "model_comparison_validation_loss.png").is_file()

    robustness_dir = results_dir / "robustness_evaluation"

    def fast_robust_training(**arguments):
        torch.manual_seed(arguments["seed"])
        return PINN(), {
            "validation_loss": [0.01],
        }

    monkeypatch.setattr(
        evaluate_robustness,
        "train_pinn",
        fast_robust_training,
    )
    monkeypatch.setattr(evaluate_robustness, "OUTPUT_DIR", robustness_dir)
    monkeypatch.setattr(evaluate_robustness, "DATASET_SAMPLES", 12)
    monkeypatch.setattr(evaluate_robustness, "EVALUATION_SAMPLES", 8)
    monkeypatch.setattr(analyze_robustness, "DATASET_SAMPLES", 12)
    monkeypatch.setattr(analyze_robustness, "EVALUATION_SAMPLES", 8)
    evaluate_robustness.main(argv=[])

    robustness_summary_path = (
        robustness_dir / "robustness_summary.json"
    )
    assert robustness_summary_path.is_file()
    assert len(
        json.loads(
            robustness_summary_path.read_text(encoding="utf-8")
        )["per_seed_results"]
    ) == 3
    assert sum(1 for _ in robustness_dir.glob("seed_*/*/pinn_model.pth")) == 6

    distribution_path = results_dir / "prediction_error_distribution.json"
    monkeypatch.setattr(
        analyze_prediction_error_distribution,
        "INPUT_DIR",
        robustness_dir,
    )
    monkeypatch.setattr(
        analyze_prediction_error_distribution,
        "OUTPUT_PATH",
        distribution_path,
    )
    analyze_prediction_error_distribution.main()
    distribution = json.loads(distribution_path.read_text(encoding="utf-8"))
    assert len(distribution["per_seed_results"]) == 3

    report_path = results_dir / "generated_reports" / "report.json"
    monkeypatch.setattr(
        generate_experiment_report,
        "MODEL_COMPARISON_PATH",
        comparison_path,
    )
    monkeypatch.setattr(
        generate_experiment_report,
        "ROBUSTNESS_PATH",
        robustness_summary_path,
    )
    monkeypatch.setattr(
        generate_experiment_report,
        "ERROR_DISTRIBUTION_PATH",
        distribution_path,
    )
    monkeypatch.setattr(generate_experiment_report, "OUTPUT_PATH", report_path)
    generate_experiment_report.main()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["best_performing_configuration"]["model"] in {
        "baseline",
        "experiment_A",
        "experiment_B",
        "experiment_C_adaptive",
    }
    assert report["robustness"]["training_seeds"] == [42, 2026, 7]
    assert report["prediction_error_distribution"]["per_seed_results"]


def test_cli_workflows_fail_clearly_for_missing_artifacts(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        train_baseline,
        "DATASET_PATH",
        tmp_path / "missing_dataset.pt",
    )
    monkeypatch.setattr(
        train_baseline,
        "OUTPUT_DIR",
        tmp_path / "baseline",
    )
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        train_baseline.main()

    monkeypatch.setattr(
        evaluate_baseline,
        "MODEL_PATH",
        tmp_path / "missing_model.pth",
    )
    with pytest.raises(FileNotFoundError, match="Model not found"):
        evaluate_baseline.main()

    monkeypatch.setattr(
        evaluate_robustness,
        "OUTPUT_DIR",
        tmp_path / "invalid_robustness",
    )
    with pytest.raises(ValueError, match="At least two seeds"):
        evaluate_robustness.run_robustness_evaluation(
            seeds=(42,),
            output_dir=tmp_path / "invalid_robustness",
            device="cpu",
        )
    assert not (tmp_path / "invalid_robustness").exists()

    with pytest.raises(FileNotFoundError, match="Required report input"):
        generate_experiment_report.generate_experiment_report(
            model_comparison_path=tmp_path / "missing_comparison.json",
            robustness_path=tmp_path / "missing_robustness.json",
            error_distribution_path=tmp_path / "missing_distribution.json",
            output_path=tmp_path / "report.json",
        )


def test_model_comparison_refuses_stale_output_files(tmp_path, monkeypatch):
    output_dir = tmp_path / "evaluations"
    output_dir.mkdir()
    stale_output = output_dir / "model_comparison.json"
    stale_output.write_text("existing", encoding="utf-8")
    monkeypatch.setattr(compare_models, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(compare_models, "PLOT_DIR", tmp_path / "plots")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        compare_models.main()

    assert stale_output.read_text(encoding="utf-8") == "existing"
