import {
  validateModelComparison,
  validateRobustness,
  validateSpatialArtifact,
  validateTemporalArtifact,
  type ModelComparisonArtifact,
  type RobustnessArtifact,
  type SpatialArtifact,
  type TemporalArtifact,
  type ValidationResult,
} from "../types/artifacts";

export const ARTIFACT_URLS = {
  comparison: "/results/evaluations/model_comparison.json",
  robustness: "/results/robustness_evaluation/robustness_summary.json",
  temporal: "/results/evaluations/time_error_analysis.json",
  spatial: "/results/evaluations/spatial_error_analysis.json",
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
