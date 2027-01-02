import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vitest/config";

const frontendDirectory = path.dirname(fileURLToPath(import.meta.url));
const repositoryDirectory = path.resolve(frontendDirectory, "..");

const artifactFiles = new Map([
  [
    "/results/evaluations/model_comparison.json",
    path.join(repositoryDirectory, "results", "evaluations", "model_comparison.json"),
  ],
  [
    "/results/robustness_evaluation/robustness_summary.json",
    path.join(
      repositoryDirectory,
      "results",
      "robustness_evaluation",
      "robustness_summary.json",
    ),
  ],
  [
    "/results/evaluations/time_error_analysis.json",
    path.join(repositoryDirectory, "results", "evaluations", "time_error_analysis.json"),
  ],
  [
    "/results/evaluations/spatial_error_analysis.json",
    path.join(repositoryDirectory, "results", "evaluations", "spatial_error_analysis.json"),
  ],
  [
    "/results/dashboard/dataset_metadata.json",
    path.join(repositoryDirectory, "results", "dashboard", "dataset_metadata.json"),
  ],
  [
    "/results/dashboard/training_history.json",
    path.join(repositoryDirectory, "results", "dashboard", "training_history.json"),
  ],
  [
    "/results/dashboard/experiment_analysis/prediction_error_distribution.json",
    path.join(
      repositoryDirectory,
      "results",
      "dashboard",
      "experiment_analysis",
      "prediction_error_distribution.json",
    ),
  ],
  [
    "/results/dashboard/experiment_analysis/experiment_report.json",
    path.join(
      repositoryDirectory,
      "results",
      "dashboard",
      "experiment_analysis",
      "experiment_report.json",
    ),
  ],
  [
    "/results/evaluations/baseline/ml_thermal_field.json",
    path.join(
      repositoryDirectory,
      "results",
      "evaluations",
      "baseline",
      "ml_thermal_field.json",
    ),
  ],
  [
    "/results/evaluations/baseline/inverse_analysis.json",
    path.join(
      repositoryDirectory,
      "results",
      "evaluations",
      "baseline",
      "inverse_analysis.json",
    ),
  ],
]);

function serveLocalArtifacts(): Plugin {
  return {
    name: "aerotwin-local-artifacts",
    configureServer(server) {
      server.middlewares.use(async (request, response, next) => {
        if (request.method !== "GET") {
          next();
          return;
        }

        const pathname = new URL(request.url ?? "/", "http://localhost").pathname;
        const artifactPath = artifactFiles.get(pathname);
        if (!artifactPath) {
          next();
          return;
        }

        try {
          const contents = await readFile(artifactPath);
          response.statusCode = 200;
          response.setHeader("Content-Type", "application/json; charset=utf-8");
          response.setHeader("Cache-Control", "no-store");
          response.end(contents);
        } catch (error) {
          if (
            typeof error === "object" &&
            error !== null &&
            "code" in error &&
            error.code === "ENOENT"
          ) {
            response.statusCode = 404;
            response.end("Artifact not found");
            return;
          }
          next(error);
        }
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), serveLocalArtifacts()],
  server: {
    host: "127.0.0.1",
  },
  test: {
    environment: "jsdom",
    setupFiles: "./src/test/setup.ts",
    restoreMocks: true,
  },
});
