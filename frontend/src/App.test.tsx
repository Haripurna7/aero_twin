import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import App from "./App";
import {
  datasetMetadataFixture,
  experimentReportFixture,
  predictionErrorDistributionFixture,
  spatialFixture,
  temporalFixture,
  trainingHistoryFixture,
} from "./test/analysisFixtures";

function artifactResponse(url: string) {
  if (url.includes("inverse_analysis")) return inverseAnalysisFixture();
  if (url.includes("ml_thermal_field")) return thermalFieldFixture();
  if (url.includes("model_comparison")) return comparisonFixture();
  if (url.includes("robustness_summary")) return robustnessFixture();
  if (url.includes("time_error_analysis")) return temporalFixture();
  if (url.includes("dataset_metadata")) return datasetMetadataFixture();
  if (url.includes("training_history")) return trainingHistoryFixture();
  if (url.includes("prediction_error_distribution")) {
    return predictionErrorDistributionFixture();
  }
  if (url.includes("experiment_report")) return experimentReportFixture();
  return spatialFixture();
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function comparisonFixture() {
  return {
    project: "AeroTwin",
    evaluation_reference: "Analytical heat-equation solution",
    evaluation_samples: 5000,
    evaluation_seed: 2026,
    models: [
      {
        model: "baseline",
        epochs: 500,
        dataset_samples: 10000,
        training_seed: 42,
        training_metrics: { final_validation_loss: 0.005 },
        independent_prediction_metrics: {
          mae: 0.05,
          rmse: 0.07,
          max_absolute_error: 0.3,
          relative_l2_error: 0.2,
        },
      },
    ],
  };
}

function robustnessFixture() {
  const rows = [42, 7].map((seed, index) => {
    const base = (index + 1) / 100;
    return {
      seed,
      baseline: {
        mae: base,
        rmse: base * 2,
        max_absolute_error: base * 3,
        relative_l2_error: base * 4,
        validation_loss: base / 10,
      },
      experiment_C_adaptive: {
        mae: base + 0.01,
        rmse: (base + 0.01) * 2,
        max_absolute_error: (base + 0.01) * 3,
        relative_l2_error: (base + 0.01) * 4,
        validation_loss: (base + 0.01) / 10,
      },
    };
  });
  const aggregate = (model: "baseline" | "experiment_C_adaptive") => {
    const metrics = Object.keys(rows[0][model]) as Array<
      keyof (typeof rows)[0]["baseline"]
    >;
    return Object.fromEntries(
      metrics.map((metric) => {
        const values = rows.map((row) => row[model][metric]);
        const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
        const standardDeviation = Math.sqrt(
          values.reduce((sum, value) => sum + (value - mean) ** 2, 0),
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
    training_configuration: { epochs: 500, dataset_samples: 10000 },
    evaluation: {
      reference: "Analytical heat-equation solution",
      samples: 5000,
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

function jsonResponse(payload: unknown) {
  return {
    ok: true,
    status: 200,
    json: async () => payload,
  };
}

function thermalFieldFixture() {
  const cells = 125;
  return {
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
      mae: 0.0508417274,
      rmse: 0.0661026788,
      max_absolute_error: 0.1838524937,
      relative_l2_error: 0.195329085,
      r2: 0.9075270202,
    },
    time_slices: [0, 0.25, 0.5, 0.75, 1].map((time) => ({
      time,
      grid_size: 5,
      analytical_temperature_k: Array(cells).fill(300),
      ml_temperature_k: Array(cells).fill(300),
      absolute_error_k: Array(cells).fill(0),
    })),
  };
}

function inverseAnalysisFixture() {
  return {
    project: "AeroTwin",
    artifact: "inverse_diffusion_recovery",
    reference: "Mock sensor data from the analytical heat solution",
    recovery: {
      method: "Differentiable least-squares fitting",
      seed: 2027,
      sensor_count: 64,
      noise_std_normalized: 0.002,
      iterations: 300,
      bootstrap_samples: 12,
      initial_diffusion: 0.0015,
      true_diffusion: 0.0030232183166720413,
      estimated_diffusion: 0.0029729357920587063,
      diffusion_absolute_error: 0.000050282524613334996,
      diffusion_relative_error: 0.016632118274768196,
      uncertainty_std: 0.00003935921122937189,
      confidence_style: "bootstrap standard deviation",
      sensor_mae: 0.0015019889688119292,
      sensor_rmse: 0.00186389428563416,
    },
    physical_parameters: {
      rho: 4430,
      cp: 560,
      length_scale: 0.01,
      time_scale: 0.1,
      true_conductivity: 7.5,
      estimated_conductivity: 7.3753,
      conductivity_relative_error: 0.0166,
    },
    loss_history: [0.1, 0.05, 0.01],
    bootstrap_estimates: [0.0029, 0.0030, 0.0031],
    sensors: Array.from({ length: 64 }, (_, index) => ({
      sensor_id: `S${String(index + 1).padStart(3, "0")}`,
      x: 0.1,
      y: 0.2,
      z: 0.3,
      tau: 0.4,
      clean_temperature: 0.5,
      observed_temperature: 0.502,
    })),
  };
}

describe("dashboard", () => {
  it("renders actual loaded comparison, robustness, temporal, and spatial results", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => Promise.resolve(jsonResponse(artifactResponse(url)))),
    );

    render(<App />);

    expect(
      await screen.findByRole(
        "heading",
        { name: "Model comparison" },
        { timeout: 5000 },
      ),
    ).toBeInTheDocument();
    expect(
      await screen.findAllByText("0.05000", {}, { timeout: 10000 }),
    ).not.toHaveLength(0);
    expect(screen.getAllByText("42 · 7")).not.toHaveLength(0);
    expect(screen.getByText("Aggregate statistics")).toBeInTheDocument();
    expect(screen.getByText("Per-seed results")).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: "Temporal error analysis" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Spatial error analysis" })).toBeInTheDocument();
    expect(screen.getByText("x1_y1_z1 · MAE 0.01700")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Temporal analysis/ })).toHaveAttribute(
      "href",
      "#temporal",
    );
    expect(screen.getByRole("link", { name: /Spatial analysis/ })).toHaveAttribute(
      "href",
      "#spatial",
    );
    expect(await screen.findByRole("heading", { name: "Dataset summary" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Training and evaluation" })).toBeInTheDocument();
    expect(screen.getByText("Normalized space-time coordinates")).toBeInTheDocument();
    expect(screen.getByText("Baseline loss history")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Dataset summary" })).toHaveAttribute(
      "href",
      "#dataset",
    );
    expect(screen.getByRole("link", { name: "Training & evaluation" })).toHaveAttribute(
      "href",
      "#training",
    );
    expect(await screen.findByRole("heading", { name: "Prediction error distribution" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Experiment report" })).toBeInTheDocument();
    expect(screen.getByText("Measured values by training seed")).toBeInTheDocument();
    expect(screen.getByText("Documented limitations")).toBeInTheDocument();
    expect(screen.getByText("The comparison does not establish statistical significance.")).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: "Turbine blade thermal field" })).toBeInTheDocument();
    expect(screen.getByText(/not a CAD-specific turbine simulation/)).toBeInTheDocument();
    const fieldSelector = await screen.findByRole("combobox", { name: "Temperature field" });
    expect(fieldSelector).toHaveValue("analytical");
    fireEvent.change(fieldSelector, { target: { value: "ml" } });
    expect(fieldSelector).toHaveValue("ml");
    expect(screen.getByRole("link", { name: "Prediction errors" })).toHaveAttribute(
      "href",
      "#prediction-errors",
    );
    expect(screen.getByRole("link", { name: "Experiment report" })).toHaveAttribute(
      "href",
      "#experiment-report",
    );
    expect(await screen.findByRole("heading", { name: "Sensor-driven thermal recovery" })).toBeInTheDocument();
    expect(screen.getByText("Inverse convergence")).toBeInTheDocument();
    expect(screen.getByText("Mock sensor measurements")).toBeInTheDocument();
  }, 15000);

  it("shows a clear missing-artifact state without metric fallbacks", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) =>
        Promise.resolve(
          url.includes("model_comparison") || url.includes("experiment_report")
            ? { ok: false, status: 404, json: async () => ({}) }
            : jsonResponse(artifactResponse(url)),
        ),
      ),
    );

    render(<App />);

    expect(await screen.findAllByText("Artifact unavailable")).not.toHaveLength(0);
    expect(screen.getAllByText("Unavailable").length).toBeGreaterThan(0);
    expect(await screen.findAllByText(/Artifact is not available/)).not.toHaveLength(0);
    expect(
      await screen.findAllByText(
        /Artifact is not available at \/results\/dashboard\/experiment_analysis\/experiment_report.json/,
      ),
    ).not.toHaveLength(0);
  });
});
