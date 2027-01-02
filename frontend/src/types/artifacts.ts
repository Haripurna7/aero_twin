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

export const DISTRIBUTION_METRICS = [
  "median_absolute_error",
  "p90_absolute_error",
  "p95_absolute_error",
  "p99_absolute_error",
  "max_absolute_error",
] as const;

export type DistributionMetric = (typeof DISTRIBUTION_METRICS)[number];

export type PredictionErrorQuantiles = Record<DistributionMetric, number>;

export interface PredictionErrorSeedResult {
  seed: number;
  baseline: PredictionErrorQuantiles;
  experiment_C_adaptive: PredictionErrorQuantiles;
}

export interface PredictionErrorDistributionArtifact {
  analysis: "absolute_prediction_error_distribution";
  reference: string;
  evaluation: {
    samples: number;
    seed: number;
    shared_independent_test_set: true;
    device: string;
  };
  training_seeds: number[];
  models: ModelName[];
  metrics: DistributionMetric[];
  per_seed_results: PredictionErrorSeedResult[];
}

export interface ExperimentReportModel {
  model: string;
  epochs: number;
  dataset_samples: number;
  training_seed: number;
  loss_weights: Record<string, number>;
  sampling_configuration: Record<string, number> | null;
  independent_prediction_metrics: PredictionMetrics;
  final_validation_loss: number;
}

export interface ExperimentReportArtifact {
  report: string;
  source_files: {
    model_comparison: string;
    robustness: string;
    prediction_error_distribution: string;
  };
  model_comparison: {
    evaluation_reference: string;
    evaluation_samples: number;
    evaluation_seed: number;
    models: ExperimentReportModel[];
  };
  robustness: {
    training_seeds: number[];
    configuration: Record<string, unknown>;
    statistics: Record<string, unknown>;
  };
  prediction_error_distribution: {
    evaluation: PredictionErrorDistributionArtifact["evaluation"];
    metrics: DistributionMetric[];
    per_seed_results: PredictionErrorSeedResult[];
  };
  best_performing_configuration: {
    model: string;
    selection_metric: string;
    selection_rule: string;
    measured_mae: number;
    epochs: number;
    dataset_samples: number;
    training_seed: number;
    loss_weights: Record<string, number>;
    sampling_configuration: Record<string, number> | null;
  };
  findings: string[];
  limitations: string[];
  experiment_configuration: Record<string, unknown>;
}

export interface ThermalFieldSlice {
  time: number;
  grid_size: number;
  analytical_temperature_k: number[];
  ml_temperature_k: number[];
  absolute_error_k: number[];
}

export interface ThermalFieldArtifact {
  project: "AeroTwin";
  artifact: "analytical_vs_ml_3d_thermal_field";
  reference: string;
  model: string;
  model_checkpoint: string;
  diffusion: number;
  reference_temperature_k: number;
  temperature_scale_k: number;
  spatial_domain: [number, number];
  time_domain: [number, number];
  grid_size: number;
  cells_per_time: number;
  device: string;
  inference: {
    batch_samples: number;
    warmup_batches: number;
    measured_batches: number;
    average_seconds: number;
    average_milliseconds: number;
  };
  comparison_metrics: {
    mae: number;
    rmse: number;
    max_absolute_error: number;
    relative_l2_error: number | null;
    r2: number | null;
  };
  time_slices: ThermalFieldSlice[];
}

export interface SensorRecord {
  sensor_id: string;
  x: number;
  y: number;
  z: number;
  tau: number;
  clean_temperature: number;
  observed_temperature: number;
}

export interface InverseAnalysisArtifact {
  project: "AeroTwin";
  artifact: "inverse_diffusion_recovery";
  reference: string;
  recovery: {
    method: string;
    seed: number;
    sensor_count: number;
    noise_std_normalized: number;
    iterations: number;
    bootstrap_samples: number;
    initial_diffusion: number;
    true_diffusion: number;
    estimated_diffusion: number;
    diffusion_absolute_error: number;
    diffusion_relative_error: number;
    uncertainty_std: number;
    confidence_style: string;
    sensor_mae: number;
    sensor_rmse: number;
  };
  physical_parameters: {
    rho: number;
    cp: number;
    length_scale: number;
    time_scale: number;
    true_conductivity: number;
    estimated_conductivity: number;
    conductivity_relative_error: number;
  };
  loss_history: number[];
  bootstrap_estimates: number[];
  sensors: SensorRecord[];
}

export function validateThermalFieldArtifact(
  value: unknown,
): ValidationResult<ThermalFieldArtifact> {
  if (
    !isRecord(value) ||
    value.project !== "AeroTwin" ||
    value.artifact !== "analytical_vs_ml_3d_thermal_field" ||
    !isPositiveInteger(value.grid_size) ||
    !isPositiveInteger(value.cells_per_time) ||
    !Array.isArray(value.time_slices)
  ) {
    return {
      success: false,
      message: "Thermal field artifact metadata is missing or invalid.",
    };
  }

  const seenTimes = new Set<number>();
  for (const [index, slice] of value.time_slices.entries()) {
    if (
      !isRecord(slice) ||
      typeof slice.time !== "number" ||
      !Number.isFinite(slice.time) ||
      slice.time < 0 ||
      slice.time > 1 ||
      seenTimes.has(slice.time) ||
      slice.grid_size !== value.grid_size ||
      !Array.isArray(slice.analytical_temperature_k) ||
      !Array.isArray(slice.ml_temperature_k) ||
      !Array.isArray(slice.absolute_error_k) ||
      slice.analytical_temperature_k.length !== value.cells_per_time ||
      slice.ml_temperature_k.length !== value.cells_per_time ||
      slice.absolute_error_k.length !== value.cells_per_time ||
      ![slice.analytical_temperature_k, slice.ml_temperature_k, slice.absolute_error_k].every(
        (values) => values.every((item) => typeof item === "number" && Number.isFinite(item)),
      )
    ) {
      return {
        success: false,
        message: `Thermal field time slice ${index + 1} is incomplete or invalid.`,
      };
    }
    seenTimes.add(slice.time);
  }

  return {
    success: true,
    data: value as unknown as ThermalFieldArtifact,
  };
}

export function validateInverseAnalysisArtifact(
  value: unknown,
): ValidationResult<InverseAnalysisArtifact> {
  if (
    !isRecord(value) ||
    value.project !== "AeroTwin" ||
    value.artifact !== "inverse_diffusion_recovery" ||
    !isRecord(value.recovery) ||
    !isRecord(value.physical_parameters) ||
    !Array.isArray(value.loss_history) ||
    !Array.isArray(value.bootstrap_estimates) ||
    !Array.isArray(value.sensors)
  ) {
    return { success: false, message: "Inverse analysis metadata is missing or invalid." };
  }

  const recovery = value.recovery;
  const finiteRecoveryKeys = [
    "noise_std_normalized",
    "initial_diffusion",
    "true_diffusion",
    "estimated_diffusion",
    "diffusion_absolute_error",
    "diffusion_relative_error",
    "uncertainty_std",
    "sensor_mae",
    "sensor_rmse",
  ];
  if (
    !finiteRecoveryKeys.every((key) =>
      typeof recovery[key] === "number" &&
      Number.isFinite(recovery[key]) &&
      recovery[key] >= 0
    ) ||
    !isPositiveInteger(recovery.sensor_count) ||
    !isPositiveInteger(recovery.iterations) ||
    !isPositiveInteger(recovery.bootstrap_samples) ||
    value.sensors.length !== recovery.sensor_count
  ) {
    return { success: false, message: "Inverse recovery measurements are incomplete or invalid." };
  }

  if (
    !value.loss_history.every((item) => typeof item === "number" && Number.isFinite(item) && item >= 0) ||
    !value.bootstrap_estimates.every((item) => typeof item === "number" && Number.isFinite(item) && item > 0)
  ) {
    return { success: false, message: "Inverse convergence or bootstrap values are invalid." };
  }

  for (const [index, sensor] of value.sensors.entries()) {
    if (
      !isRecord(sensor) ||
      typeof sensor.sensor_id !== "string" ||
      !["x", "y", "z", "tau", "clean_temperature", "observed_temperature"].every(
        (key) => typeof sensor[key] === "number" && Number.isFinite(sensor[key]),
      )
    ) {
      return { success: false, message: `Sensor record ${index + 1} is incomplete or invalid.` };
    }
  }

  return { success: true, data: value as unknown as InverseAnalysisArtifact };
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

function validateNonNegativeInteger(value: unknown): value is number {
  return (
    typeof value === "number" &&
    Number.isInteger(value) &&
    value >= 0
  );
}

function validateDistributionMetrics(
  value: unknown,
): value is PredictionErrorQuantiles {
  if (
    !isRecord(value) ||
    Object.keys(value).length !== DISTRIBUTION_METRICS.length ||
    !DISTRIBUTION_METRICS.every((metric) =>
      isNonNegativeFinite(value[metric]),
    )
  ) {
    return false;
  }

  for (let index = 1; index < DISTRIBUTION_METRICS.length; index += 1) {
    const previous = value[DISTRIBUTION_METRICS[index - 1]];
    const current = value[DISTRIBUTION_METRICS[index]];
    if (
      !isNonNegativeFinite(previous) ||
      !isNonNegativeFinite(current) ||
      current < previous
    ) {
      return false;
    }
  }
  return true;
}

function validateDistributionRows(
  value: unknown,
  expectedSeeds: number[],
): value is PredictionErrorSeedResult[] {
  if (!Array.isArray(value) || value.length !== expectedSeeds.length) {
    return false;
  }
  return value.every(
    (row, index) =>
      isRecord(row) &&
      row.seed === expectedSeeds[index] &&
      Object.keys(row).length === 3 &&
      validateDistributionMetrics(row.baseline) &&
      validateDistributionMetrics(row.experiment_C_adaptive),
  );
}

export function validatePredictionErrorDistribution(
  value: unknown,
): ValidationResult<PredictionErrorDistributionArtifact> {
  const expectedModels: ModelName[] = [
    "baseline",
    "experiment_C_adaptive",
  ];
  if (
    !isRecord(value) ||
    value.analysis !== "absolute_prediction_error_distribution" ||
    typeof value.reference !== "string" ||
    value.reference.length === 0 ||
    !isRecord(value.evaluation) ||
    !isPositiveInteger(value.evaluation.samples) ||
    !validateNonNegativeInteger(value.evaluation.seed) ||
    value.evaluation.shared_independent_test_set !== true ||
    typeof value.evaluation.device !== "string" ||
    value.evaluation.device.length === 0 ||
    !Array.isArray(value.training_seeds) ||
    value.training_seeds.length === 0 ||
    !value.training_seeds.every(validateNonNegativeInteger) ||
    new Set(value.training_seeds).size !== value.training_seeds.length ||
    !Array.isArray(value.models) ||
    value.models.length !== expectedModels.length ||
    value.models.some((name, index) => name !== expectedModels[index]) ||
    !Array.isArray(value.metrics) ||
    value.metrics.length !== DISTRIBUTION_METRICS.length ||
    value.metrics.some(
      (metric, index) => metric !== DISTRIBUTION_METRICS[index],
    ) ||
    !validateDistributionRows(value.per_seed_results, value.training_seeds)
  ) {
    return {
      success: false,
      message: "Prediction error distribution is incomplete or invalid.",
    };
  }

  return {
    success: true,
    data: value as unknown as PredictionErrorDistributionArtifact,
  };
}

function validateFiniteNumberRecord(
  value: unknown,
): value is Record<string, number> {
  return (
    isRecord(value) &&
    Object.keys(value).length > 0 &&
    Object.values(value).every(
      (entry) => typeof entry === "number" && Number.isFinite(entry),
    )
  );
}

function validateReportModel(value: unknown): value is ExperimentReportModel {
  return (
    isRecord(value) &&
    typeof value.model === "string" &&
    value.model.length > 0 &&
    isPositiveInteger(value.epochs) &&
    isPositiveInteger(value.dataset_samples) &&
    isPositiveInteger(value.training_seed) &&
    validateFiniteNumberRecord(value.loss_weights) &&
    (value.sampling_configuration === null ||
      validateFiniteNumberRecord(value.sampling_configuration)) &&
    validatePredictionMetrics(value.independent_prediction_metrics) &&
    isNonNegativeFinite(value.final_validation_loss)
  );
}

function validateReportSourceFiles(value: unknown): boolean {
  const sourceKeys = [
    "model_comparison",
    "robustness",
    "prediction_error_distribution",
  ];
  return (
    isRecord(value) &&
    Object.keys(value).length === sourceKeys.length &&
    sourceKeys.every(
      (key) => typeof value[key] === "string" && value[key].length > 0,
    )
  );
}

export function validateExperimentReport(
  value: unknown,
): ValidationResult<ExperimentReportArtifact> {
  if (
    !isRecord(value) ||
    typeof value.report !== "string" ||
    value.report.length === 0 ||
    !validateReportSourceFiles(value.source_files) ||
    !isRecord(value.model_comparison) ||
    typeof value.model_comparison.evaluation_reference !== "string" ||
    !isPositiveInteger(value.model_comparison.evaluation_samples) ||
    !validateNonNegativeInteger(value.model_comparison.evaluation_seed) ||
    !Array.isArray(value.model_comparison.models) ||
    value.model_comparison.models.length === 0 ||
    !value.model_comparison.models.every(validateReportModel) ||
    !isRecord(value.robustness) ||
    !Array.isArray(value.robustness.training_seeds) ||
    !value.robustness.training_seeds.every(validateNonNegativeInteger) ||
    !isRecord(value.robustness.configuration) ||
    !isRecord(value.robustness.statistics) ||
    !isRecord(value.prediction_error_distribution) ||
    !isRecord(value.prediction_error_distribution.evaluation) ||
    !isPositiveInteger(
      value.prediction_error_distribution.evaluation.samples,
    ) ||
    !validateNonNegativeInteger(
      value.prediction_error_distribution.evaluation.seed,
    ) ||
    value.prediction_error_distribution.evaluation.shared_independent_test_set !==
      true ||
    typeof value.prediction_error_distribution.evaluation.device !== "string" ||
    !Array.isArray(value.prediction_error_distribution.metrics) ||
    value.prediction_error_distribution.metrics.length !==
      DISTRIBUTION_METRICS.length ||
    value.prediction_error_distribution.metrics.some(
      (metric, index) => metric !== DISTRIBUTION_METRICS[index],
    ) ||
    !validateDistributionRows(
      value.prediction_error_distribution.per_seed_results,
      value.robustness.training_seeds,
    ) ||
    !isRecord(value.best_performing_configuration) ||
    typeof value.best_performing_configuration.model !== "string" ||
    !isNonNegativeFinite(
      value.best_performing_configuration.measured_mae,
    ) ||
    value.best_performing_configuration.selection_metric !==
      "independent_prediction_metrics.mae" ||
    value.best_performing_configuration.selection_rule !==
      "lowest measured MAE; lower is better" ||
    !isPositiveInteger(value.best_performing_configuration.epochs) ||
    !isPositiveInteger(value.best_performing_configuration.dataset_samples) ||
    !isPositiveInteger(value.best_performing_configuration.training_seed) ||
    !validateFiniteNumberRecord(
      value.best_performing_configuration.loss_weights,
    ) ||
    (value.best_performing_configuration.sampling_configuration !== null &&
      !validateFiniteNumberRecord(
        value.best_performing_configuration.sampling_configuration,
      )) ||
    !Array.isArray(value.findings) ||
    value.findings.length === 0 ||
    !value.findings.every(
      (finding) => typeof finding === "string" && finding.length > 0,
    ) ||
    !Array.isArray(value.limitations) ||
    value.limitations.length === 0 ||
    !value.limitations.every(
      (limitation) => typeof limitation === "string" && limitation.length > 0,
    ) ||
    !isRecord(value.experiment_configuration)
  ) {
    return {
      success: false,
      message: "Experiment report is incomplete or invalid.",
    };
  }

  const bestModel = value.model_comparison.models.reduce((best, model) =>
    model.independent_prediction_metrics.mae <
    best.independent_prediction_metrics.mae
      ? model
      : best,
  );
  if (
    value.best_performing_configuration.model !== bestModel.model ||
    value.best_performing_configuration.measured_mae !==
      bestModel.independent_prediction_metrics.mae
  ) {
    return {
      success: false,
      message: "Experiment report best-model selection is inconsistent.",
    };
  }

  return {
    success: true,
    data: value as unknown as ExperimentReportArtifact,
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
