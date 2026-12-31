import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_prediction_error_distribution import (
    generate_error_distribution_report,
)
from scripts.analyze_robustness import validate_robustness_outputs
from scripts.generate_experiment_report import generate_experiment_report
from src.io_utils import staged_output_directory


ROBUSTNESS_PATH = ROOT / "results" / "robustness_evaluation"
MODEL_COMPARISON_PATH = (
    ROOT / "results" / "evaluations" / "model_comparison.json"
)
OUTPUT_DIRECTORY = ROOT / "results" / "dashboard" / "experiment_analysis"


def export_dashboard_analysis(output_directory=OUTPUT_DIRECTORY):
    output_directory = Path(output_directory)
    try:
        relative_output = output_directory.relative_to(ROOT).as_posix()
    except ValueError:
        relative_output = output_directory.name

    distribution_name = "prediction_error_distribution.json"
    report_name = "experiment_report.json"
    distribution_source = f"{relative_output}/{distribution_name}"
    source_files = {
        "model_comparison": "results/evaluations/model_comparison.json",
        "robustness": "results/robustness_evaluation/robustness_summary.json",
        "prediction_error_distribution": distribution_source,
    }

    with staged_output_directory(output_directory) as staged_directory:
        summary, _ = validate_robustness_outputs(ROBUSTNESS_PATH)
        distribution_path = staged_directory / distribution_name
        generate_error_distribution_report(
            summary=summary,
            checkpoint_dir=ROBUSTNESS_PATH,
            output_path=distribution_path,
            device="cpu",
        )
        report_path = staged_directory / report_name
        generate_experiment_report(
            model_comparison_path=MODEL_COMPARISON_PATH,
            robustness_path=ROBUSTNESS_PATH / "robustness_summary.json",
            error_distribution_path=distribution_path,
            output_path=report_path,
            source_files=source_files,
        )

    return (
        output_directory / distribution_name,
        output_directory / report_name,
    )


def main():
    distribution_path, report_path = export_dashboard_analysis()
    print("Saved prediction error distributions:", distribution_path)
    print("Saved experiment report:", report_path)


if __name__ == "__main__":
    main()
