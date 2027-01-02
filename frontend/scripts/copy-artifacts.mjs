import { copyFile, mkdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptsDirectory = path.dirname(fileURLToPath(import.meta.url));
const frontendDirectory = path.resolve(scriptsDirectory, "..");
const repositoryDirectory = path.resolve(frontendDirectory, "..");

const artifacts = [
  [
    "results/evaluations/model_comparison.json",
    "dist/results/evaluations/model_comparison.json",
  ],
  [
    "results/robustness_evaluation/robustness_summary.json",
    "dist/results/robustness_evaluation/robustness_summary.json",
  ],
  [
    "results/evaluations/time_error_analysis.json",
    "dist/results/evaluations/time_error_analysis.json",
  ],
  [
    "results/evaluations/spatial_error_analysis.json",
    "dist/results/evaluations/spatial_error_analysis.json",
  ],
  [
    "results/dashboard/dataset_metadata.json",
    "dist/results/dashboard/dataset_metadata.json",
  ],
  [
    "results/dashboard/training_history.json",
    "dist/results/dashboard/training_history.json",
  ],
  [
    "results/dashboard/experiment_analysis/prediction_error_distribution.json",
    "dist/results/dashboard/experiment_analysis/prediction_error_distribution.json",
  ],
  [
    "results/dashboard/experiment_analysis/experiment_report.json",
    "dist/results/dashboard/experiment_analysis/experiment_report.json",
  ],
  [
    "results/evaluations/baseline/ml_thermal_field.json",
    "dist/results/evaluations/baseline/ml_thermal_field.json",
  ],
  [
    "results/evaluations/baseline/inverse_analysis.json",
    "dist/results/evaluations/baseline/inverse_analysis.json",
  ],
];

for (const [source, destination] of artifacts) {
  const sourcePath = path.join(repositoryDirectory, source);
  const destinationPath = path.join(frontendDirectory, destination);
  try {
    await mkdir(path.dirname(destinationPath), { recursive: true });
    await copyFile(sourcePath, destinationPath);
    console.log(`Included artifact: ${source}`);
  } catch (error) {
    if (error?.code === "ENOENT") {
      console.warn(`Artifact unavailable at build time: ${source}`);
      continue;
    }
    throw error;
  }
}
