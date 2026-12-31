import { describe, expect, it, vi } from "vitest";
import {
  loadJsonArtifact,
} from "./artifactService";
import { validateModelComparison } from "../types/artifacts";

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
});
