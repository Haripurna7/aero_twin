import { describe, expect, it } from "vitest";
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
} from "./artifacts";
import {
  datasetMetadataFixture,
  experimentReportFixture,
  predictionErrorDistributionFixture,
  spatialFixture,
  temporalFixture,
  trainingHistoryFixture,
} from "../test/analysisFixtures";

function comparisonFixture() {
  return {
    project: "AeroTwin",
    evaluation_reference: "Analytical heat-equation solution",
    evaluation_samples: 40,
    evaluation_seed: 2026,
    models: [
      {
        model: "baseline",
        epochs: 5,
        dataset_samples: 100,
        training_seed: 42,
        training_metrics: { final_validation_loss: 0.02 },
        independent_prediction_metrics: {
          mae: 0.1,
          rmse: 0.12,
          max_absolute_error: 0.3,
          relative_l2_error: 0.2,
        },
      },
    ],
  };
}

function robustnessFixture() {
  const rows = [
    {
      seed: 42,
      baseline: {
        mae: 0.1,
        rmse: 0.12,
        max_absolute_error: 0.3,
        relative_l2_error: 0.2,
        validation_loss: 0.01,
      },
      experiment_C_adaptive: {
        mae: 0.12,
        rmse: 0.14,
        max_absolute_error: 0.32,
        relative_l2_error: 0.22,
        validation_loss: 0.012,
      },
    },
    {
      seed: 7,
      baseline: {
        mae: 0.2,
        rmse: 0.22,
        max_absolute_error: 0.4,
        relative_l2_error: 0.3,
        validation_loss: 0.02,
      },
      experiment_C_adaptive: {
        mae: 0.22,
        rmse: 0.24,
        max_absolute_error: 0.42,
        relative_l2_error: 0.32,
        validation_loss: 0.022,
      },
    },
  ];
  const aggregate = (model: "baseline" | "experiment_C_adaptive") => {
    const metrics = Object.keys(rows[0][model]) as Array<
      keyof (typeof rows)[0]["baseline"]
    >;
    return Object.fromEntries(
      metrics.map((metric) => {
        const values = rows.map((row) => row[model][metric]);
        const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
        const standardDeviation = Math.sqrt(
          values.reduce((sum, value) => sum + (value - mean) ** 2, 0) /
            (values.length - 1),
        );
        return [
          metric,
          { mean, standard_deviation: standardDeviation },
        ];
      }),
    );
  };

  return {
    experiment: "multi_seed_robustness_evaluation",
    models: ["baseline", "experiment_C_adaptive"],
    training_seeds: [42, 7],
    training_configuration: { epochs: 5, dataset_samples: 100 },
    evaluation: {
      reference: "Analytical heat-equation solution",
      samples: 40,
      seed: 314159,
      shared_independent_test_set: true,
      device: "cpu",
    },
    standard_deviation: "sample (ddof=1)",
    per_seed_results: rows,
    aggregate_statistics: {
      baseline: aggregate("baseline"),
      experiment_C_adaptive: aggregate("experiment_C_adaptive"),
    },
  };
}

describe("artifact validators", () => {
  it("accepts a complete model comparison", () => {
    expect(validateModelComparison(comparisonFixture()).success).toBe(true);
  });

  it("rejects non-finite or incomplete comparison metrics", () => {
    const comparison = comparisonFixture();
    comparison.models[0].independent_prediction_metrics.mae = Number.NaN;
    expect(validateModelComparison(comparison)).toMatchObject({
      success: false,
    });
  });

  it("accepts robustness rows when aggregates match the measured seeds", () => {
    expect(validateRobustness(robustnessFixture()).success).toBe(true);
  });

  it("rejects robustness summaries with mismatched aggregates", () => {
    const summary = robustnessFixture();
    summary.aggregate_statistics.baseline.mae.mean = 10;
    expect(validateRobustness(summary)).toMatchObject({
      success: false,
      message: "Robustness aggregates do not match the per-seed measurements.",
    });
  });

  it("rejects incomplete or duplicate robustness seeds", () => {
    const summary = robustnessFixture();
    summary.training_seeds = [42, 42];
    expect(validateRobustness(summary)).toMatchObject({
      success: false,
      message: "Robustness training seeds are missing or invalid.",
    });
  });

  it("accepts complete temporal and spatial analysis artifacts", () => {
    expect(validateTemporalArtifact(temporalFixture()).success).toBe(true);
    expect(validateSpatialArtifact(spatialFixture()).success).toBe(true);
  });

  it("rejects incomplete temporal slices and non-finite spatial metrics", () => {
    const temporal = temporalFixture();
    temporal.models.baseline.time_slices[1].mae = Number.NaN;
    expect(validateTemporalArtifact(temporal)).toMatchObject({
      success: false,
    });

    const spatial = spatialFixture();
    spatial.models.baseline.time_slices[0].regions[0].mae = Number.POSITIVE_INFINITY;
    expect(validateSpatialArtifact(spatial)).toMatchObject({
      success: false,
    });
  });

  it("rejects duplicate spatial grid indices", () => {
    const spatial = spatialFixture();
    spatial.models.baseline.time_slices[0].regions[1].grid_index = [0, 0, 0];
    expect(validateSpatialArtifact(spatial)).toMatchObject({
      success: false,
      message: expect.stringContaining("duplicated or inconsistent"),
    });
  });

  it("validates dataset metadata tensor shapes, splits, and generation fields", () => {
    expect(validateDatasetMetadata(datasetMetadataFixture()).success).toBe(true);

    const invalid = datasetMetadataFixture();
    invalid.training_samples = 15;
    expect(validateDatasetMetadata(invalid)).toMatchObject({
      success: false,
      message: "Dataset metadata is missing or invalid.",
    });
  });

  it("validates complete per-update training loss history", () => {
    expect(validateTrainingHistory(trainingHistoryFixture()).success).toBe(true);

    const invalid = trainingHistoryFixture();
    invalid.loss_history[1].validation_loss = Number.NaN;
    expect(validateTrainingHistory(invalid)).toMatchObject({
      success: false,
      message: "Training loss values at update 2 are invalid.",
    });
  });

  it("validates measured per-seed prediction-error quantiles", () => {
    expect(
      validatePredictionErrorDistribution(
        predictionErrorDistributionFixture(),
      ).success,
    ).toBe(true);

    const invalid = predictionErrorDistributionFixture();
    invalid.per_seed_results[0].baseline.p95_absolute_error = 0;
    expect(validatePredictionErrorDistribution(invalid)).toMatchObject({
      success: false,
      message: "Prediction error distribution is incomplete or invalid.",
    });
  });

  it("validates report findings, comparisons, and best-model measurements", () => {
    expect(validateExperimentReport(experimentReportFixture()).success).toBe(
      true,
    );

    const invalid = experimentReportFixture();
    invalid.best_performing_configuration.measured_mae = 0.9;
    expect(validateExperimentReport(invalid)).toMatchObject({
      success: false,
      message: "Experiment report best-model selection is inconsistent.",
    });
  });

  it("validates complete 3D analytical-versus-ML thermal fields", () => {
    const cells = 125;
    const field = {
      project: "AeroTwin",
      artifact: "analytical_vs_ml_3d_thermal_field",
      reference: "Analytical heat-equation solution",
      model: "baseline",
      model_checkpoint: "results/models/baseline/pinn_model.pth",
      diffusion: 0.0030232183166720413,
      reference_temperature_k: 300,
      temperature_scale_k: 100,
      spatial_domain: [0, 1],
      time_domain: [0, 1],
      grid_size: 5,
      cells_per_time: cells,
      device: "cpu",
      inference: {
        batch_samples: 625,
        warmup_batches: 1,
        measured_batches: 20,
        average_seconds: 0.001,
        average_milliseconds: 1,
      },
      comparison_metrics: {
        mae: 0.05,
        rmse: 0.06,
        max_absolute_error: 0.18,
        relative_l2_error: 0.19,
        r2: 0.91,
      },
      time_slices: [0, 0.25, 0.5, 0.75, 1].map((time) => ({
        time,
        grid_size: 5,
        analytical_temperature_k: Array(cells).fill(300),
        ml_temperature_k: Array(cells).fill(300),
        absolute_error_k: Array(cells).fill(0),
      })),
    };

    expect(validateThermalFieldArtifact(field).success).toBe(true);

    const invalid = structuredClone(field);
    invalid.time_slices[1].absolute_error_k = [];
    expect(validateThermalFieldArtifact(invalid).success).toBe(false);
  });

  it("validates inverse diffusion recovery measurements and sensors", () => {
    const sensors = Array.from({ length: 2 }, (_, index) => ({
      sensor_id: `S${index + 1}`,
      x: 0.1,
      y: 0.2,
      z: 0.3,
      tau: 0.4,
      clean_temperature: 0.5,
      observed_temperature: 0.502,
    }));
    const artifact = {
      project: "AeroTwin",
      artifact: "inverse_diffusion_recovery",
      reference: "Mock sensor data",
      recovery: {
        method: "Differentiable least-squares fitting",
        seed: 2027,
        sensor_count: 2,
        noise_std_normalized: 0.002,
        iterations: 300,
        bootstrap_samples: 12,
        initial_diffusion: 0.0015,
        true_diffusion: 0.0030232183,
        estimated_diffusion: 0.0029729358,
        diffusion_absolute_error: 0.0000502825,
        diffusion_relative_error: 0.0166,
        uncertainty_std: 0.0000393592,
        confidence_style: "bootstrap standard deviation",
        sensor_mae: 0.0015,
        sensor_rmse: 0.00186,
      },
      physical_parameters: {
        rho: 4430,
        cp: 560,
        length_scale: 0.01,
        time_scale: 0.1,
        true_conductivity: 7.5,
        estimated_conductivity: 7.375,
        conductivity_relative_error: 0.0167,
      },
      loss_history: [0.1, 0.05, 0.01],
      bootstrap_estimates: [0.0029, 0.0030],
      sensors,
    };

    expect(validateInverseAnalysisArtifact(artifact).success).toBe(true);

    const invalid = structuredClone(artifact);
    invalid.sensors[0].observed_temperature = Number.NaN;
    expect(validateInverseAnalysisArtifact(invalid).success).toBe(false);
  });
});
