export const COMPARISON_METRICS = [
  "mae",
  "rmse",
  "max_absolute_error",
  "relative_l2_error",
] as const;

export const ROBUSTNESS_METRICS = [
  ...COMPARISON_METRICS,
  "validation_loss",
] as const;
export const SPATIAL_METRICS = [
  "mae",
  "rmse",
  "max_absolute_error",
  "relative_l2_error",
] as const;

export type ComparisonMetric = (typeof COMPARISON_METRICS)[number];
export type RobustnessMetric = (typeof ROBUSTNESS_METRICS)[number];
export type SpatialMetric = (typeof SPATIAL_METRICS)[number];
export type ModelName = "baseline" | "experiment_C_adaptive";
export type ComparisonModelName =
  | ModelName
  | "experiment_A"
  | "experiment_B";

export interface PredictionMetrics {
  mae: number;
  rmse: number;
  max_absolute_error: number;
  relative_l2_error: number;
}

export interface ModelComparisonRecord {
  model: ComparisonModelName;
  epochs: number;
  dataset_samples: number;
  training_seed: number;
  training_metrics: {
    final_validation_loss: number;
  };
  independent_prediction_metrics: PredictionMetrics;
}

export interface ModelComparisonArtifact {
  project: "AeroTwin";
  evaluation_reference: string;
  evaluation_samples: number;
  evaluation_seed: number;
  models: ModelComparisonRecord[];
}

export interface RobustnessMetrics extends PredictionMetrics {
  validation_loss: number;
}

export interface RobustnessSeedRecord {
  seed: number;
  baseline: RobustnessMetrics;
  experiment_C_adaptive: RobustnessMetrics;
}

export interface AggregateMetric {
  mean: number;
  standard_deviation: number;
}

export type ModelAggregates = Record<RobustnessMetric, AggregateMetric>;

export interface RobustnessArtifact {
  experiment: "multi_seed_robustness_evaluation";
  models: ModelName[];
  training_seeds: number[];
  training_configuration: {
    epochs: number;
    dataset_samples: number;
    [key: string]: unknown;
  };
  evaluation: {
    reference: string;
    samples: number;
    seed: number;
    shared_independent_test_set: true;
    device: string;
  };
  standard_deviation: "sample (ddof=1)";
  per_seed_results: RobustnessSeedRecord[];
  aggregate_statistics: Record<ModelName, ModelAggregates>;
}

export interface TemporalSlice {
  time: number;
  sample_count: number;
  mae: number;
  rmse: number;
  max_absolute_error: number;
  relative_l2_error: number;
}

export interface TemporalModelResults {
  evaluation_reference: string;
  random_seed: number;
  spatial_sample_count: number;
  spatial_sampling: string;
  time_slices: TemporalSlice[];
}

export interface TemporalArtifact {
  project: "AeroTwin";
  evaluation_reference: string;
  diffusion: number;
  time_points: number[];
  spatial_samples: number;
  random_seed: number;
  device: string;
  models: Record<ModelName, TemporalModelResults>;
}

export interface SpatialRegion {
  region_id: string;
  grid_index: [number, number, number];
  lower_bounds: [number, number, number];
  upper_bounds: [number, number, number];
  sample_count: number;
  mae: number;
  rmse: number;
  max_absolute_error: number;
  relative_l2_error: number;
}

export interface SpatialTimeSlice {
  time: number;
  regions: SpatialRegion[];
}

export interface SpatialModelResults {
  evaluation_reference: string;
  random_seed: number;
  regions_per_axis: number;
  total_regions: number;
  samples_per_region: number;
  total_samples_per_time: number;
  spatial_sampling: string;
  time_slices: SpatialTimeSlice[];
}

export interface SpatialArtifact {
  project: "AeroTwin";
  evaluation_reference: string;
  diffusion: number;
  time_points: number[];
  regions_per_axis: number;
  samples_per_region: number;
  random_seed: number;
  device: string;
  models: Record<ModelName, SpatialModelResults>;
}

export interface DatasetMetadataArtifact {
  project: "AeroTwin";
  source_file: string;
  sample_count: number;
  training_samples: number;
  validation_samples: number;
  training_random_seed: number;
  inputs: {
    variable_names: ["X", "Y", "Z", "tau"];
    dimension: 4;
    shape: [number, 4];
    dtype: string;
    observed_minimum: number;
    observed_maximum: number;
    coordinate_domain: [number, number];
  };
  target: {
    name: string;
    description: string;
    dimension: 1;
    shape: [number, 1];
    dtype: string;
    observed_minimum: number;
    observed_maximum: number;
  };
  generation: {
    random_seed: number | null;
    diffusion: number | null;
    sampling: string | null;
    settings_verified: boolean;
  };
}

export interface TrainingLossRecord {
  update: number;
  total_loss: number;
  data_loss: number;
  pde_loss: number;
  initial_condition_loss: number;
  boundary_condition_loss: number;
  validation_loss: number;
}

export interface TrainingHistoryArtifact {
  project: "AeroTwin";
  source_file: string;
  training: {
    configured_epochs: number;
    optimizer_updates: number;
    updates_per_configured_epoch: 1;
    training_samples: number;
    validation_samples: number;
    training_random_seed: number;
    step_semantics: string;
  };
  loss_history: TrainingLossRecord[];
}

export type ValidationResult<T> =
  | { success: true; data: T }
  | { success: false; message: string };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isNonNegativeFinite(value: unknown): value is number {
  return (
    typeof value === "number" &&
    Number.isFinite(value) &&
    value >= 0
  );
}

function isPositiveInteger(value: unknown): value is number {
  return Number.isInteger(value) && typeof value === "number" && value > 0;
}

function validatePredictionMetrics(value: unknown): value is PredictionMetrics {
  if (!isRecord(value)) {
    return false;
  }
  return COMPARISON_METRICS.every((metric) =>
    isNonNegativeFinite(value[metric]),
  );
}

function validateRobustnessMetrics(value: unknown): value is RobustnessMetrics {
  if (!isRecord(value)) {
    return false;
  }
  return (
    COMPARISON_METRICS.every((metric) =>
      isNonNegativeFinite(value[metric]),
    ) && isNonNegativeFinite(value.validation_loss)
  );
}

export function validateModelComparison(
  value: unknown,
): ValidationResult<ModelComparisonArtifact> {
  if (!isRecord(value) || value.project !== "AeroTwin") {
    return { success: false, message: "Expected an AeroTwin comparison object." };
  }
  if (
    !isPositiveInteger(value.evaluation_samples) ||
    !Number.isInteger(value.evaluation_seed) ||
    typeof value.evaluation_seed !== "number" ||
    value.evaluation_seed < 0 ||
    typeof value.evaluation_reference !== "string"
  ) {
    return {
      success: false,
      message: "Comparison evaluation metadata is missing or invalid.",
    };
  }
  if (!Array.isArray(value.models) || value.models.length === 0) {
    return { success: false, message: "Comparison has no model results." };
  }

  const names = new Set<string>();
  for (const [index, model] of value.models.entries()) {
    if (
      !isRecord(model) ||
      typeof model.model !== "string" ||
      model.model.length === 0 ||
      names.has(model.model) ||
      !isPositiveInteger(model.epochs) ||
      !isPositiveInteger(model.dataset_samples) ||
      !Number.isInteger(model.training_seed) ||
      typeof model.training_seed !== "number" ||
      model.training_seed < 0 ||
      !isRecord(model.training_metrics) ||
      !isNonNegativeFinite(
        model.training_metrics.final_validation_loss,
      ) ||
      !validatePredictionMetrics(
        model.independent_prediction_metrics,
      )
    ) {
      return {
        success: false,
        message: `Comparison model record ${index + 1} is incomplete or invalid.`,
      };
    }
    names.add(model.model);
  }

  return {
    success: true,
    data: value as unknown as ModelComparisonArtifact,
  };
}

function closeEnough(actual: number, expected: number): boolean {
  return Math.abs(actual - expected) <= 1e-10 * Math.max(1, Math.abs(expected));
}

function calculateAggregate(values: number[]): AggregateMetric {
  const mean = values.reduce((sum, item) => sum + item, 0) / values.length;
  const variance =
    values.reduce((sum, item) => sum + (item - mean) ** 2, 0) /
    (values.length - 1);
  return { mean, standard_deviation: Math.sqrt(variance) };
}

function validateAggregates(
  value: unknown,
  rows: RobustnessSeedRecord[],
): value is Record<ModelName, ModelAggregates> {
  if (!isRecord(value)) {
    return false;
  }

  for (const model of ["baseline", "experiment_C_adaptive"] as const) {
    const modelAggregate = value[model];
    if (!isRecord(modelAggregate)) {
      return false;
    }
    for (const metric of ROBUSTNESS_METRICS) {
      const actual = modelAggregate[metric];
      if (
        !isRecord(actual) ||
        !isNonNegativeFinite(actual.mean) ||
        !isNonNegativeFinite(actual.standard_deviation)
      ) {
        return false;
      }
      const expected = calculateAggregate(
        rows.map((row) => row[model][metric]),
      );
      if (
        !closeEnough(actual.mean, expected.mean) ||
        !closeEnough(actual.standard_deviation, expected.standard_deviation)
      ) {
        return false;
      }
    }
  }
  return true;
}

const COMPARISON_MODEL_NAMES: ModelName[] = [
  "baseline",
  "experiment_C_adaptive",
];

function validateModelPair(value: unknown): value is Record<ModelName, unknown> {
  return (
    isRecord(value) &&
    Object.keys(value).length === COMPARISON_MODEL_NAMES.length &&
    COMPARISON_MODEL_NAMES.every((name) => name in value)
  );
}

function validateTimePoints(value: unknown): value is number[] {
  return (
    Array.isArray(value) &&
    value.length > 0 &&
    value.every(
      (time) =>
        typeof time === "number" &&
        Number.isFinite(time) &&
        time >= 0 &&
        time <= 1,
    ) &&
    value.every((time, index) => index === 0 || time > value[index - 1])
  );
}

function validateEvaluationMetadata(value: Record<string, unknown>): boolean {
  return (
    value.project === "AeroTwin" &&
    typeof value.evaluation_reference === "string" &&
    value.evaluation_reference.length > 0 &&
    isNonNegativeFinite(value.diffusion) &&
    value.diffusion > 0 &&
    Number.isInteger(value.random_seed) &&
    typeof value.random_seed === "number" &&
    value.random_seed >= 0 &&
    typeof value.device === "string" &&
    value.device.length > 0
  );
}

function validateObservedRange(
  value: Record<string, unknown>,
  minimumKey: string,
  maximumKey: string,
): boolean {
  const minimum = value[minimumKey];
  const maximum = value[maximumKey];
  return (
    isNonNegativeFinite(minimum) &&
    isNonNegativeFinite(maximum) &&
    maximum >= minimum &&
    maximum <= 1
  );
}

export function validateDatasetMetadata(
  value: unknown,
): ValidationResult<DatasetMetadataArtifact> {
  if (
    !isRecord(value) ||
    value.project !== "AeroTwin" ||
    typeof value.source_file !== "string" ||
    value.source_file.length === 0 ||
    !isPositiveInteger(value.sample_count) ||
    !isPositiveInteger(value.training_samples) ||
    !isPositiveInteger(value.validation_samples) ||
    value.training_samples + value.validation_samples !== value.sample_count ||
    !Number.isInteger(value.training_random_seed) ||
    typeof value.training_random_seed !== "number" ||
    value.training_random_seed < 0 ||
    !isRecord(value.inputs) ||
    !isRecord(value.target) ||
    !isRecord(value.generation)
  ) {
    return {
      success: false,
      message: "Dataset metadata is missing or invalid.",
    };
  }

  const inputs = value.inputs;
  const target = value.target;
  const generation = value.generation;
  if (
    inputs.dimension !== 4 ||
    !Array.isArray(inputs.variable_names) ||
    inputs.variable_names.length !== 4 ||
    inputs.variable_names.some(
      (name, index) =>
        name !== ["X", "Y", "Z", "tau"][index],
    ) ||
    !Array.isArray(inputs.shape) ||
    inputs.shape.length !== 2 ||
    inputs.shape[0] !== value.sample_count ||
    inputs.shape[1] !== 4 ||
    typeof inputs.dtype !== "string" ||
    inputs.dtype.length === 0 ||
    !validateObservedRange(inputs, "observed_minimum", "observed_maximum") ||
    !Array.isArray(inputs.coordinate_domain) ||
    inputs.coordinate_domain.length !== 2 ||
    inputs.coordinate_domain[0] !== 0 ||
    inputs.coordinate_domain[1] !== 1 ||
    target.dimension !== 1 ||
    !Array.isArray(target.shape) ||
    target.shape.length !== 2 ||
    target.shape[0] !== value.sample_count ||
    target.shape[1] !== 1 ||
    typeof target.name !== "string" ||
    target.name.length === 0 ||
    typeof target.description !== "string" ||
    target.description.length === 0 ||
    typeof target.dtype !== "string" ||
    target.dtype.length === 0 ||
    !validateObservedRange(target, "observed_minimum", "observed_maximum")
  ) {
    return {
      success: false,
      message: "Dataset tensor dimensions or values are invalid.",
    };
  }

  if (
    typeof generation.settings_verified !== "boolean" ||
    (generation.settings_verified &&
      (!Number.isInteger(generation.random_seed) ||
        typeof generation.random_seed !== "number" ||
        generation.random_seed < 0 ||
        !isNonNegativeFinite(generation.diffusion) ||
        generation.diffusion === 0 ||
        typeof generation.sampling !== "string" ||
        generation.sampling.length === 0)) ||
    (!generation.settings_verified &&
      (generation.random_seed !== null ||
        generation.diffusion !== null ||
        generation.sampling !== null))
  ) {
    return {
      success: false,
      message: "Dataset generation metadata is invalid.",
    };
  }

  return {
    success: true,
    data: value as unknown as DatasetMetadataArtifact,
  };
}

export function validateTrainingHistory(
  value: unknown,
): ValidationResult<TrainingHistoryArtifact> {
  if (
    !isRecord(value) ||
    value.project !== "AeroTwin" ||
    typeof value.source_file !== "string" ||
    value.source_file.length === 0 ||
    !isRecord(value.training) ||
    !Array.isArray(value.loss_history)
  ) {
    return {
      success: false,
      message: "Training history is missing or invalid.",
    };
  }

  const training = value.training;
  const lossHistory = value.loss_history;
  if (
    !isPositiveInteger(training.configured_epochs) ||
    !isPositiveInteger(training.optimizer_updates) ||
    training.configured_epochs !== training.optimizer_updates ||
    training.updates_per_configured_epoch !== 1 ||
    !isPositiveInteger(training.training_samples) ||
    !isPositiveInteger(training.validation_samples) ||
    !Number.isInteger(training.training_random_seed) ||
    typeof training.training_random_seed !== "number" ||
    training.training_random_seed < 0 ||
    typeof training.step_semantics !== "string" ||
    training.step_semantics.length === 0 ||
    lossHistory.length !== training.optimizer_updates
  ) {
    return {
      success: false,
      message: "Training update metadata is incomplete or inconsistent.",
    };
  }

  const lossKeys = [
    "total_loss",
    "data_loss",
    "pde_loss",
    "initial_condition_loss",
    "boundary_condition_loss",
    "validation_loss",
  ] as const;
  for (const [index, row] of lossHistory.entries()) {
    if (
      !isRecord(row) ||
      row.update !== index + 1 ||
      !lossKeys.every((key) => isNonNegativeFinite(row[key]))
    ) {
      return {
        success: false,
        message: `Training loss values at update ${index + 1} are invalid.`,
      };
    }
  }

  return {
    success: true,
    data: value as unknown as TrainingHistoryArtifact,
  };
}

function validateSpatialMetrics(value: unknown): value is SpatialRegion {
  return (
    isRecord(value) &&
    typeof value.region_id === "string" &&
    value.region_id.length > 0 &&
    SPATIAL_METRICS.every((metric) => isNonNegativeFinite(value[metric]))
  );
}

export function validateTemporalArtifact(
  value: unknown,
): ValidationResult<TemporalArtifact> {
  if (
    !isRecord(value) ||
    !validateEvaluationMetadata(value) ||
    !validateTimePoints(value.time_points) ||
    !isPositiveInteger(value.spatial_samples) ||
    !validateModelPair(value.models)
  ) {
    return {
      success: false,
      message: "Temporal analysis metadata is missing or invalid.",
    };
  }

  for (const modelName of COMPARISON_MODEL_NAMES) {
    const model = value.models[modelName];
    if (
      !isRecord(model) ||
      model.evaluation_reference !== value.evaluation_reference ||
      model.random_seed !== value.random_seed ||
      model.spatial_sample_count !== value.spatial_samples ||
      typeof model.spatial_sampling !== "string" ||
      !Array.isArray(model.time_slices) ||
      model.time_slices.length !== value.time_points.length
    ) {
      return {
        success: false,
        message: `Temporal results for ${modelName} are incomplete.`,
      };
    }

    for (const [index, row] of model.time_slices.entries()) {
      if (
        !isRecord(row) ||
        row.time !== value.time_points[index] ||
        row.sample_count !== value.spatial_samples ||
        !SPATIAL_METRICS.every((metric) => isNonNegativeFinite(row[metric]))
      ) {
        return {
          success: false,
          message: `Temporal metrics for ${modelName} at index ${index} are invalid.`,
        };
      }
    }
  }

  return { success: true, data: value as unknown as TemporalArtifact };
}

export function validateSpatialArtifact(
  value: unknown,
): ValidationResult<SpatialArtifact> {
  if (
    !isRecord(value) ||
    !validateEvaluationMetadata(value) ||
    !validateTimePoints(value.time_points) ||
    !isPositiveInteger(value.regions_per_axis) ||
    !isPositiveInteger(value.samples_per_region) ||
    !validateModelPair(value.models)
  ) {
    return {
      success: false,
      message: "Spatial analysis metadata is missing or invalid.",
    };
  }

  const axisSize = value.regions_per_axis;
  const expectedRegionCount = axisSize ** 3;
  for (const modelName of COMPARISON_MODEL_NAMES) {
    const model = value.models[modelName];
    if (
      !isRecord(model) ||
      model.evaluation_reference !== value.evaluation_reference ||
      model.random_seed !== value.random_seed ||
      model.regions_per_axis !== axisSize ||
      model.total_regions !== expectedRegionCount ||
      model.samples_per_region !== value.samples_per_region ||
      model.total_samples_per_time !==
        expectedRegionCount * value.samples_per_region ||
      typeof model.spatial_sampling !== "string" ||
      !Array.isArray(model.time_slices) ||
      model.time_slices.length !== value.time_points.length
    ) {
      return {
        success: false,
        message: `Spatial results for ${modelName} are incomplete.`,
      };
    }

    for (const [sliceIndex, slice] of model.time_slices.entries()) {
      if (
        !isRecord(slice) ||
        slice.time !== value.time_points[sliceIndex] ||
        !Array.isArray(slice.regions) ||
        slice.regions.length !== expectedRegionCount
      ) {
        return {
          success: false,
          message: `Spatial regions for ${modelName} at index ${sliceIndex} are incomplete.`,
        };
      }

      const observedIndices = new Set<string>();
      for (const region of slice.regions) {
        if (
          !validateSpatialMetrics(region) ||
          region.sample_count !== value.samples_per_region ||
          !Array.isArray(region.grid_index) ||
          region.grid_index.length !== 3 ||
          !region.grid_index.every(
            (index) =>
              Number.isInteger(index) && index >= 0 && index < axisSize,
          ) ||
          !Array.isArray(region.lower_bounds) ||
          !Array.isArray(region.upper_bounds) ||
          region.lower_bounds.length !== 3 ||
          region.upper_bounds.length !== 3 ||
          !region.lower_bounds.every(
            (bound) =>
              typeof bound === "number" &&
              Number.isFinite(bound) &&
              bound >= 0 &&
              bound <= 1,
          ) ||
          !region.upper_bounds.every(
            (bound) =>
              typeof bound === "number" &&
              Number.isFinite(bound) &&
              bound > 0 &&
              bound <= 1,
          )
        ) {
          return {
            success: false,
            message: `A spatial region for ${modelName} at index ${sliceIndex} is invalid.`,
          };
        }

        const [i, j, k] = region.grid_index;
        const indexKey = `${i}:${j}:${k}`;
        if (
          region.region_id !== `x${i}_y${j}_z${k}` ||
          observedIndices.has(indexKey)
        ) {
          return {
            success: false,
            message: `Spatial region indices for ${modelName} are duplicated or inconsistent.`,
          };
        }
        observedIndices.add(indexKey);
      }
    }
  }

  return { success: true, data: value as unknown as SpatialArtifact };
}

export function validateRobustness(
  value: unknown,
): ValidationResult<RobustnessArtifact> {
  if (
    !isRecord(value) ||
    value.experiment !== "multi_seed_robustness_evaluation" ||
    value.standard_deviation !== "sample (ddof=1)"
  ) {
    return { success: false, message: "Unexpected robustness summary format." };
  }
  if (
    !Array.isArray(value.models) ||
    value.models.length !== 2 ||
    value.models[0] !== "baseline" ||
    value.models[1] !== "experiment_C_adaptive"
  ) {
    return {
      success: false,
      message: "Robustness summary must contain baseline and Experiment C.",
    };
  }
  if (
    !Array.isArray(value.training_seeds) ||
    value.training_seeds.length < 2 ||
    value.training_seeds.some(
      (seed) =>
        !Number.isInteger(seed) ||
        typeof seed !== "number" ||
        seed < 0,
    ) ||
    new Set(value.training_seeds).size !== value.training_seeds.length
  ) {
    return {
      success: false,
      message: "Robustness training seeds are missing or invalid.",
    };
  }
  if (
    !isRecord(value.evaluation) ||
    typeof value.evaluation.reference !== "string" ||
    !isPositiveInteger(value.evaluation.samples) ||
    !Number.isInteger(value.evaluation.seed) ||
    typeof value.evaluation.seed !== "number" ||
    value.evaluation.seed < 0 ||
    value.evaluation.shared_independent_test_set !== true ||
    typeof value.evaluation.device !== "string"
  ) {
    return {
      success: false,
      message: "Robustness evaluation metadata is missing or invalid.",
    };
  }
  if (
    !isRecord(value.training_configuration) ||
    !isPositiveInteger(value.training_configuration.epochs) ||
    !isPositiveInteger(value.training_configuration.dataset_samples)
  ) {
    return {
      success: false,
      message: "Robustness training configuration is invalid.",
    };
  }
  if (
    !Array.isArray(value.per_seed_results) ||
    value.per_seed_results.length !== value.training_seeds.length
  ) {
    return {
      success: false,
      message: "Robustness per-seed results are incomplete.",
    };
  }

  const rows: RobustnessSeedRecord[] = [];
  for (const [index, row] of value.per_seed_results.entries()) {
    const expectedSeed = value.training_seeds[index];
    if (
      !isRecord(row) ||
      row.seed !== expectedSeed ||
      !validateRobustnessMetrics(row.baseline) ||
      !validateRobustnessMetrics(row.experiment_C_adaptive)
    ) {
      return {
        success: false,
        message: `Robustness results for seed ${String(expectedSeed)} are invalid.`,
      };
    }
    rows.push(row as unknown as RobustnessSeedRecord);
  }

  if (!validateAggregates(value.aggregate_statistics, rows)) {
    return {
      success: false,
      message: "Robustness aggregates do not match the per-seed measurements.",
    };
  }

  return {
    success: true,
    data: value as unknown as RobustnessArtifact,
  };
}
