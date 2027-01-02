import {
  validateModelComparison,
  validateRobustness,
  validateDatasetMetadata,
  validateExperimentReport,
  validatePredictionErrorDistribution,
  validateSpatialArtifact,
  validateTemporalArtifact,
  validateTrainingHistory,
  validateThermalFieldArtifact,
  validateInverseAnalysisArtifact,
  type DatasetMetadataArtifact,
  type ExperimentReportArtifact,
  type ModelComparisonArtifact,
  type PredictionErrorDistributionArtifact,
  type RobustnessArtifact,
  type SpatialArtifact,
  type TemporalArtifact,
  type TrainingHistoryArtifact,
  type ThermalFieldArtifact,
  type InverseAnalysisArtifact,
  type ValidationResult,
} from "../types/artifacts";

export const ARTIFACT_URLS = {
  comparison: "/results/evaluations/model_comparison.json",
  robustness: "/results/robustness_evaluation/robustness_summary.json",
  temporal: "/results/evaluations/time_error_analysis.json",
  spatial: "/results/evaluations/spatial_error_analysis.json",
  datasetMetadata: "/results/dashboard/dataset_metadata.json",
  trainingHistory: "/results/dashboard/training_history.json",
  predictionErrorDistribution:
    "/results/dashboard/experiment_analysis/prediction_error_distribution.json",
  experimentReport:
    "/results/dashboard/experiment_analysis/experiment_report.json",
  thermalField:
    "/results/evaluations/baseline/ml_thermal_field.json",
  inverse:
    "/results/evaluations/baseline/inverse_analysis.json",
} as const;

export type ArtifactErrorKind = "missing" | "network" | "invalid";

export class ArtifactLoadError extends Error {
  constructor(
    public readonly kind: ArtifactErrorKind,
    message: string,
  ) {
    super(message);
    this.name = "ArtifactLoadError";
  }
}

type JsonValidator<T> = (value: unknown) => ValidationResult<T>;

export async function loadJsonArtifact<T>(
  url: string,
  validator: JsonValidator<T>,
  request: typeof fetch = fetch,
): Promise<T> {
  let response: Response;
  try {
    response = await request(url, { headers: { Accept: "application/json" } });
  } catch {
    throw new ArtifactLoadError(
      "network",
      "Could not reach the static artifact files.",
    );
  }

  if (response.status === 404) {
    throw new ArtifactLoadError(
      "missing",
      `Artifact is not available at ${url}.`,
    );
  }
  if (!response.ok) {
    throw new ArtifactLoadError(
      "network",
      `Artifact request failed with status ${response.status}.`,
    );
  }

  let value: unknown;
  try {
    value = await response.json();
  } catch {
    throw new ArtifactLoadError(
      "invalid",
      "Artifact is not valid JSON.",
    );
  }

  const validation = validator(value);
  if (!validation.success) {
    throw new ArtifactLoadError("invalid", validation.message);
  }
  return validation.data;
}

export function loadModelComparison(
  request: typeof fetch = fetch,
): Promise<ModelComparisonArtifact> {
  return loadJsonArtifact(
    ARTIFACT_URLS.comparison,
    validateModelComparison,
    request,
  );
}

export function loadRobustness(
  request: typeof fetch = fetch,
): Promise<RobustnessArtifact> {
  return loadJsonArtifact(
    ARTIFACT_URLS.robustness,
    validateRobustness,
    request,
  );
}

export function loadTemporalAnalysis(
  request: typeof fetch = fetch,
): Promise<TemporalArtifact> {
  return loadJsonArtifact(
    ARTIFACT_URLS.temporal,
    validateTemporalArtifact,
    request,
  );
}

export function loadSpatialAnalysis(
  request: typeof fetch = fetch,
): Promise<SpatialArtifact> {
  return loadJsonArtifact(
    ARTIFACT_URLS.spatial,
    validateSpatialArtifact,
    request,
  );
}

export function loadDatasetMetadata(
  request: typeof fetch = fetch,
): Promise<DatasetMetadataArtifact> {
  return loadJsonArtifact(
    ARTIFACT_URLS.datasetMetadata,
    validateDatasetMetadata,
    request,
  );
}

export function loadTrainingHistory(
  request: typeof fetch = fetch,
): Promise<TrainingHistoryArtifact> {
  return loadJsonArtifact(
    ARTIFACT_URLS.trainingHistory,
    validateTrainingHistory,
    request,
  );
}

export function loadPredictionErrorDistribution(
  request: typeof fetch = fetch,
): Promise<PredictionErrorDistributionArtifact> {
  return loadJsonArtifact(
    ARTIFACT_URLS.predictionErrorDistribution,
    validatePredictionErrorDistribution,
    request,
  );
}

export function loadExperimentReport(
  request: typeof fetch = fetch,
): Promise<ExperimentReportArtifact> {
  return loadJsonArtifact(
    ARTIFACT_URLS.experimentReport,
    validateExperimentReport,
    request,
  );
}

export function loadThermalField(
  request: typeof fetch = fetch,
): Promise<ThermalFieldArtifact> {
  return loadJsonArtifact(
    ARTIFACT_URLS.thermalField,
    validateThermalFieldArtifact,
    request,
  );
}

export function loadInverseAnalysis(
  request: typeof fetch = fetch,
): Promise<InverseAnalysisArtifact> {
  return loadJsonArtifact(
    ARTIFACT_URLS.inverse,
    validateInverseAnalysisArtifact,
    request,
  );
}
