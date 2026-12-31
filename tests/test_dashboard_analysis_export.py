import json

import pytest

from scripts import export_dashboard_analysis as dashboard_export


def test_dashboard_analysis_export_uses_safe_atomic_outputs(tmp_path, monkeypatch):
    output_directory = tmp_path / "dashboard-analysis"
    monkeypatch.setattr(
        dashboard_export,
        "ROBUSTNESS_PATH",
        tmp_path / "robustness",
    )
    monkeypatch.setattr(
        dashboard_export,
        "MODEL_COMPARISON_PATH",
        tmp_path / "comparison.json",
    )
    monkeypatch.setattr(
        dashboard_export,
        "validate_robustness_outputs",
        lambda path: ({"training_seeds": [42]}, {}),
    )

    def write_distribution(summary, checkpoint_dir, output_path, device):
        assert summary == {"training_seeds": [42]}
        assert checkpoint_dir == tmp_path / "robustness"
        assert device == "cpu"
        output_path.write_text('{"per_seed_results": []}', encoding="utf-8")

    def write_report(
        model_comparison_path,
        robustness_path,
        error_distribution_path,
        output_path,
        source_files,
    ):
        assert model_comparison_path == tmp_path / "comparison.json"
        assert robustness_path == tmp_path / "robustness" / "robustness_summary.json"
        assert json.loads(error_distribution_path.read_text()) == {
            "per_seed_results": [],
        }
        assert source_files["prediction_error_distribution"] == (
            "dashboard-analysis/prediction_error_distribution.json"
        )
        output_path.write_text(
            json.dumps({"source_files": source_files}),
            encoding="utf-8",
        )

    monkeypatch.setattr(
        dashboard_export,
        "generate_error_distribution_report",
        write_distribution,
    )
    monkeypatch.setattr(
        dashboard_export,
        "generate_experiment_report",
        write_report,
    )

    distribution_path, report_path = dashboard_export.export_dashboard_analysis(
        output_directory
    )

    assert distribution_path.is_file()
    assert report_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8"))["source_files"][
        "prediction_error_distribution"
    ] == "dashboard-analysis/prediction_error_distribution.json"


def test_dashboard_analysis_export_refuses_an_existing_output_directory(
    tmp_path,
    monkeypatch,
):
    output_directory = tmp_path / "existing-output"
    output_directory.mkdir()
    monkeypatch.setattr(
        dashboard_export,
        "validate_robustness_outputs",
        lambda path: pytest.fail("Existing output should be rejected first."),
    )

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        dashboard_export.export_dashboard_analysis(output_directory)
