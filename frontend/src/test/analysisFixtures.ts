import type {
  DatasetMetadataArtifact,
  ExperimentReportArtifact,
  PredictionErrorDistributionArtifact,
  SpatialArtifact,
  TemporalArtifact,
  TrainingHistoryArtifact,
} from "../types/artifacts";

const timePoints = [0, 1];
const modelNames = ["baseline", "experiment_C_adaptive"] as const;

export function temporalFixture(): TemporalArtifact {
  const models = Object.fromEntries(
    modelNames.map((name, modelIndex) => [
      name,
      {
        evaluation_reference: "Analytical heat-equation solution",
        random_seed: 2026,
        spatial_sample_count: 16,
        spatial_sampling: "uniform",
        time_slices: timePoints.map((time, index) => ({
          time,
          sample_count: 16,
          mae: 0.01 + modelIndex * 0.01 + index * 0.005,
          rmse: 0.02 + modelIndex * 0.01 + index * 0.005,
          max_absolute_error: 0.04 + modelIndex * 0.01 + index * 0.005,
          relative_l2_error: 0.03 + modelIndex * 0.01 + index * 0.005,
        })),
      },
    ]),
  ) as TemporalArtifact["models"];

  return {
    project: "AeroTwin",
    evaluation_reference: "Analytical heat-equation solution",
    diffusion: 0.1,
    time_points: timePoints,
    spatial_samples: 16,
    random_seed: 2026,
    device: "cpu",
    models,
  };
}

export function spatialFixture(): SpatialArtifact {
  const regionsPerAxis = 2;
  const samplesPerRegion = 4;
  const models = Object.fromEntries(
    modelNames.map((name, modelIndex) => [
      name,
      {
        evaluation_reference: "Analytical heat-equation solution",
        random_seed: 2026,
        regions_per_axis: regionsPerAxis,
        total_regions: regionsPerAxis ** 3,
        samples_per_region: samplesPerRegion,
        total_samples_per_time: regionsPerAxis ** 3 * samplesPerRegion,
        spatial_sampling: "stratified grid",
        time_slices: timePoints.map((time) => ({
          time,
          regions: Array.from({ length: regionsPerAxis ** 3 }, (_, flatIndex) => {
            const x = flatIndex % regionsPerAxis;
            const y = Math.floor(flatIndex / regionsPerAxis) % regionsPerAxis;
            const z = Math.floor(flatIndex / regionsPerAxis ** 2);
            const mae = 0.01 + modelIndex * 0.01 + flatIndex * 0.001;
            return {
              region_id: `x${x}_y${y}_z${z}`,
              grid_index: [x, y, z] as [number, number, number],
              lower_bounds: [
                x / regionsPerAxis,
                y / regionsPerAxis,
                z / regionsPerAxis,
              ] as [number, number, number],
              upper_bounds: [
                (x + 1) / regionsPerAxis,
                (y + 1) / regionsPerAxis,
                (z + 1) / regionsPerAxis,
              ] as [number, number, number],
              sample_count: samplesPerRegion,
              mae,
              rmse: mae + 0.01,
              max_absolute_error: mae + 0.02,
              relative_l2_error: mae + 0.03,
            };
          }),
        })),
      },
    ]),
  ) as SpatialArtifact["models"];

  return {
    project: "AeroTwin",
    evaluation_reference: "Analytical heat-equation solution",
    diffusion: 0.1,
    time_points: timePoints,
    regions_per_axis: regionsPerAxis,
    samples_per_region: samplesPerRegion,
    random_seed: 2026,
    device: "cpu",
    models,
  };
}

export function datasetMetadataFixture(): DatasetMetadataArtifact {
  return {
    project: "AeroTwin",
    source_file: "thermal_dataset.pt",
    sample_count: 16,
    training_samples: 12,
    validation_samples: 4,
    training_random_seed: 42,
    inputs: {
      variable_names: ["X", "Y", "Z", "tau"],
      dimension: 4,
      shape: [16, 4],
      dtype: "torch.float32",
      observed_minimum: 0.01,
      observed_maximum: 0.99,
      coordinate_domain: [0, 1],
    },
    target: {
      name: "u",
      description: "Normalized analytical temperature.",
      dimension: 1,
      shape: [16, 1],
      dtype: "torch.float32",
      observed_minimum: 0.01,
      observed_maximum: 0.8,
    },
    generation: {
      random_seed: 42,
      diffusion: 0.0030232183166720413,
      sampling: "Uniform torch.rand samples over [0, 1]^4.",
      settings_verified: true,
    },
  };
}

export function trainingHistoryFixture(): TrainingHistoryArtifact {
  return {
    project: "AeroTwin",
    source_file: "training_history.pt",
    training: {
      configured_epochs: 2,
      optimizer_updates: 2,
      updates_per_configured_epoch: 1,
      training_samples: 12,
      validation_samples: 4,
      training_random_seed: 42,
      step_semantics:
        "Each configured epoch records one minibatch optimizer update.",
    },
    loss_history: [
      {
        update: 1,
        total_loss: 0.8,
        data_loss: 0.4,
        pde_loss: 0.2,
        initial_condition_loss: 0.1,
        boundary_condition_loss: 0.08,
        validation_loss: 0.5,
      },
      {
        update: 2,
        total_loss: 0.4,
        data_loss: 0.2,
        pde_loss: 0.1,
        initial_condition_loss: 0.05,
        boundary_condition_loss: 0.04,
        validation_loss: 0.3,
      },
    ],
  };
}

export function predictionErrorDistributionFixture(): PredictionErrorDistributionArtifact {
  const trainingSeeds = [42, 2026, 7];
  const models = ["baseline", "experiment_C_adaptive"] as const;
  const perSeedResults = trainingSeeds.map((seed, seedIndex) => {
    const makeQuantiles = (modelIndex: number) => {
      const median = 0.01 + seedIndex * 0.001 + modelIndex * 0.002;
      return {
        median_absolute_error: median,
        p90_absolute_error: median + 0.01,
        p95_absolute_error: median + 0.015,
        p99_absolute_error: median + 0.02,
        max_absolute_error: median + 0.025,
      };
    };
    return {
      seed,
      baseline: makeQuantiles(0),
      experiment_C_adaptive: makeQuantiles(1),
    };
  });

  return {
    analysis: "absolute_prediction_error_distribution",
    reference: "Analytical heat-equation solution",
    evaluation: {
      samples: 40,
      seed: 314159,
      shared_independent_test_set: true,
      device: "cpu",
    },
    training_seeds: trainingSeeds,
    models: [...models],
    metrics: [
      "median_absolute_error",
      "p90_absolute_error",
      "p95_absolute_error",
      "p99_absolute_error",
      "max_absolute_error",
    ],
    per_seed_results: perSeedResults,
  };
}

export function experimentReportFixture(): ExperimentReportArtifact {
  const distribution = predictionErrorDistributionFixture();
  const comparisonModels: ExperimentReportArtifact["model_comparison"]["models"] =
    [
      {
        model: "baseline",
        epochs: 500,
        dataset_samples: 10000,
        training_seed: 42,
        loss_weights: { pde: 1, initial: 1, boundary: 1 },
        sampling_configuration: null,
        independent_prediction_metrics: {
          mae: 0.05,
          rmse: 0.07,
          max_absolute_error: 0.3,
          relative_l2_error: 0.2,
        },
        final_validation_loss: 0.005,
      },
      {
        model: "experiment_C_adaptive",
        epochs: 500,
        dataset_samples: 10000,
        training_seed: 42,
        loss_weights: { pde: 1, initial: 1, boundary: 1 },
        sampling_configuration: {
          n_pde_candidates: 1024,
          adaptive_fraction: 0.75,
        },
        independent_prediction_metrics: {
          mae: 0.06,
          rmse: 0.08,
          max_absolute_error: 0.32,
          relative_l2_error: 0.21,
        },
        final_validation_loss: 0.006,
      },
    ];

  return {
    report: "AeroTwin PINN experiment report",
    source_files: {
      model_comparison: "results/evaluations/model_comparison.json",
      robustness: "results/robustness_evaluation/robustness_summary.json",
      prediction_error_distribution:
        "results/dashboard/experiment_analysis/prediction_error_distribution.json",
    },
    model_comparison: {
      evaluation_reference: "Analytical heat-equation solution",
      evaluation_samples: 40,
      evaluation_seed: 2026,
      models: comparisonModels,
    },
    robustness: {
      training_seeds: distribution.training_seeds,
      configuration: { epochs: 500 },
      statistics: { baseline: { mae: { mean: 0.05 } } },
    },
    prediction_error_distribution: {
      evaluation: distribution.evaluation,
      metrics: distribution.metrics,
      per_seed_results: distribution.per_seed_results,
    },
    best_performing_configuration: {
      model: "baseline",
      selection_metric: "independent_prediction_metrics.mae",
      selection_rule: "lowest measured MAE; lower is better",
      measured_mae: 0.05,
      epochs: 500,
      dataset_samples: 10000,
      training_seed: 42,
      loss_weights: { pde: 1, initial: 1, boundary: 1 },
      sampling_configuration: null,
    },
    findings: [
      "The model comparison's lowest single-run independent MAE was measured for baseline.",
      "Baseline had the lower measured mean MAE across the recorded seeds.",
    ],
    limitations: [
      "Robustness statistics are based on three training seeds.",
      "The comparison does not establish statistical significance.",
    ],
    experiment_configuration: { robustness_training: { epochs: 500 } },
  };
}
