import { copyFile, mkdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptsDirectory = path.dirname(fileURLToPath(import.meta.url));
const frontendDirectory = path.resolve(scriptsDirectory, "..");
const repositoryDirectory = path.resolve(frontendDirectory, "..");

const artifacts = [
  [
    "results/evaluations/model_comparison.json",
    "dist/results/evaluations/model_comparison.json",
  ],
  [
    "results/robustness_evaluation/robustness_summary.json",
    "dist/results/robustness_evaluation/robustness_summary.json",
  ],
];

for (const [source, destination] of artifacts) {
  const sourcePath = path.join(repositoryDirectory, source);
  const destinationPath = path.join(frontendDirectory, destination);
  try {
    await mkdir(path.dirname(destinationPath), { recursive: true });
    await copyFile(sourcePath, destinationPath);
    console.log(`Included artifact: ${source}`);
  } catch (error) {
    if (error?.code === "ENOENT") {
      console.warn(`Artifact unavailable at build time: ${source}`);
      continue;
    }
    throw error;
  }
}
