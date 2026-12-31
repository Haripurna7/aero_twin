import { describe, expect, it, vi } from "vitest";
import {
  ARTIFACT_URLS,
  loadDatasetMetadata,
  loadExperimentReport,
  loadPredictionErrorDistribution,
  loadSpatialAnalysis,
  loadTemporalAnalysis,
  loadTrainingHistory,
  loadJsonArtifact,
} from "./artifactService";
import { validateModelComparison } from "../types/artifacts";
import {
  datasetMetadataFixture,
  experimentReportFixture,
  predictionErrorDistributionFixture,
  spatialFixture,
  temporalFixture,
  trainingHistoryFixture,
} from "../test/analysisFixtures";

const validComparison = {
  project: "AeroTwin",
  evaluation_reference: "Analytical heat-equation solution",
  evaluation_samples: 1,
  evaluation_seed: 1,
  models: [
    {
      model: "baseline",
      epochs: 1,
      dataset_samples: 1,
      training_seed: 1,
      training_metrics: { final_validation_loss: 0 },
      independent_prediction_metrics: {
        mae: 0,
        rmse: 0,
        max_absolute_error: 0,
        relative_l2_error: 0,
      },
    },
  ],
};

function response(status: number, payload: unknown) {
  return {
    status,
    ok: status >= 200 && status < 300,
    json: vi.fn().mockResolvedValue(payload),
  } as unknown as Response;
}

describe("static JSON artifact service", () => {
  it("loads and validates JSON", async () => {
    const request = vi.fn().mockResolvedValue(response(200, validComparison));
    const result = await loadJsonArtifact(
      "/comparison.json",
      validateModelComparison,
      request,
    );
    expect(result).toMatchObject({ project: "AeroTwin" });
    expect(request).toHaveBeenCalledWith(
      "/comparison.json",
      { headers: { Accept: "application/json" } },
    );
  });

  it("reports a missing artifact distinctly", async () => {
    const request = vi.fn().mockResolvedValue(response(404, {}));
    await expect(
      loadJsonArtifact("/missing.json", validateModelComparison, request),
    ).rejects.toMatchObject({ kind: "missing" });
  });

  it("reports invalid data distinctly", async () => {
    const request = vi.fn().mockResolvedValue(response(200, { models: [] }));
    await expect(
      loadJsonArtifact("/invalid.json", validateModelComparison, request),
    ).rejects.toMatchObject({ kind: "invalid" });
  });

  it("reports network failures without substituting values", async () => {
    const request = vi.fn().mockRejectedValue(new Error("offline"));
    await expect(
      loadJsonArtifact("/comparison.json", validateModelComparison, request),
    ).rejects.toMatchObject({ kind: "network" });
  });

  it("loads both temporal and spatial analysis through their static artifact paths", async () => {
    const request = vi
      .fn()
      .mockResolvedValueOnce(response(200, temporalFixture()))
      .mockResolvedValueOnce(response(200, spatialFixture()));

    await expect(loadTemporalAnalysis(request)).resolves.toMatchObject({
      time_points: [0, 1],
    });
    await expect(loadSpatialAnalysis(request)).resolves.toMatchObject({
      regions_per_axis: 2,
    });
    expect(request).toHaveBeenNthCalledWith(
      1,
      ARTIFACT_URLS.temporal,
      { headers: { Accept: "application/json" } },
    );
    expect(request).toHaveBeenNthCalledWith(
      2,
      ARTIFACT_URLS.spatial,
      { headers: { Accept: "application/json" } },
    );
  });

  it("distinguishes missing and invalid analysis files", async () => {
    const missing = vi.fn().mockResolvedValue(response(404, {}));
    await expect(loadTemporalAnalysis(missing)).rejects.toMatchObject({
      kind: "missing",
    });

    const invalid = vi.fn().mockResolvedValue(response(200, { models: {} }));
    await expect(loadSpatialAnalysis(invalid)).rejects.toMatchObject({
      kind: "invalid",
    });
  });

  it("loads dataset metadata and training history from dashboard artifacts", async () => {
    const request = vi
      .fn()
      .mockResolvedValueOnce(response(200, datasetMetadataFixture()))
      .mockResolvedValueOnce(response(200, trainingHistoryFixture()));

    await expect(loadDatasetMetadata(request)).resolves.toMatchObject({
      sample_count: 16,
    });
    await expect(loadTrainingHistory(request)).resolves.toMatchObject({
      training: { optimizer_updates: 2 },
    });
    expect(request).toHaveBeenNthCalledWith(
      1,
      ARTIFACT_URLS.datasetMetadata,
      { headers: { Accept: "application/json" } },
    );
    expect(request).toHaveBeenNthCalledWith(
      2,
      ARTIFACT_URLS.trainingHistory,
      { headers: { Accept: "application/json" } },
    );
  });

  it("reports missing and invalid dashboard artifacts", async () => {
    const missing = vi.fn().mockResolvedValue(response(404, {}));
    await expect(loadDatasetMetadata(missing)).rejects.toMatchObject({
      kind: "missing",
    });

    const invalid = vi.fn().mockResolvedValue(response(200, { loss_history: [] }));
    await expect(loadTrainingHistory(invalid)).rejects.toMatchObject({
      kind: "invalid",
    });
  });

  it("loads prediction distributions and experiment reports from safe dashboard paths", async () => {
    const request = vi
      .fn()
      .mockResolvedValueOnce(response(200, predictionErrorDistributionFixture()))
      .mockResolvedValueOnce(response(200, experimentReportFixture()));

    await expect(loadPredictionErrorDistribution(request)).resolves.toMatchObject({
      training_seeds: [42, 2026, 7],
    });
    await expect(loadExperimentReport(request)).resolves.toMatchObject({
      report: "AeroTwin PINN experiment report",
    });
    expect(request).toHaveBeenNthCalledWith(
      1,
      ARTIFACT_URLS.predictionErrorDistribution,
      { headers: { Accept: "application/json" } },
    );
    expect(request).toHaveBeenNthCalledWith(
      2,
      ARTIFACT_URLS.experimentReport,
      { headers: { Accept: "application/json" } },
    );
  });

  it("shows missing and invalid states for prediction and report artifacts", async () => {
    const missing = vi.fn().mockResolvedValue(response(404, {}));
    await expect(loadPredictionErrorDistribution(missing)).rejects.toMatchObject({
      kind: "missing",
    });

    const invalid = vi.fn().mockResolvedValue(response(200, { report: "incomplete" }));
    await expect(loadExperimentReport(invalid)).rejects.toMatchObject({
      kind: "invalid",
    });
  });
});
