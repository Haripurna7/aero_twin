import type { SpatialArtifact, TemporalArtifact } from "../types/artifacts";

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
