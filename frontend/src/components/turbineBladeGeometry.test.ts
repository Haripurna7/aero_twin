import { describe, expect, it } from "vitest";
import { createTurbineBladeGeometry } from "./turbineBladeGeometry";
import type { ThermalFieldArtifact } from "../types/artifacts";

function measuredField(): ThermalFieldArtifact {
  const gridValues = Array.from({ length: 125 }, (_, index) => {
    const x = Math.floor(index / 25);
    const z = index % 5;
    return 300 + 20 * x + 8 * z;
  });
  return {
    project: "AeroTwin",
    artifact: "analytical_vs_ml_3d_thermal_field",
    reference: "Analytical heat-equation solution",
    model: "baseline",
    model_checkpoint: "checkpoint.pth",
    diffusion: 0.003,
    reference_temperature_k: 300,
    temperature_scale_k: 100,
    spatial_domain: [0, 1],
    time_domain: [0, 1],
    grid_size: 5,
    cells_per_time: 125,
    device: "cpu",
    inference: {
      batch_samples: 625,
      warmup_batches: 1,
      measured_batches: 20,
      average_seconds: 0.001,
      average_milliseconds: 1,
    },
    comparison_metrics: {
      mae: 0.1,
      rmse: 0.1,
      max_absolute_error: 0.2,
      relative_l2_error: 0.1,
      r2: 0.9,
    },
    time_slices: [
      {
        time: 0,
        grid_size: 5,
        analytical_temperature_k: gridValues,
        ml_temperature_k: gridValues,
        absolute_error_k: gridValues.map((value) => value - 300),
      },
    ],
  };
}

describe("turbine blade thermal geometry", () => {
  it("creates a curved, tapered blade mesh with a continuous temperature color field", () => {
    const geometry = createTurbineBladeGeometry(0, undefined, "analytical");
    geometry.computeBoundingBox();
    const positions = geometry.getAttribute("position");
    const colors = geometry.getAttribute("color");
    const colorValues = Array.from(colors.array as ArrayLike<number>);

    expect(positions.count).toBe(2 * 33 * 49);
    expect(geometry.index?.count).toBeGreaterThan(positions.count);
    expect(geometry.boundingBox?.max.y).toBeCloseTo(1.55);
    expect(geometry.boundingBox?.max.x).toBeGreaterThan(
      geometry.boundingBox!.min.x,
    );
    expect(new Set(colorValues.map((value) => value.toFixed(3))).size).toBeGreaterThan(4);
    expect(colorValues.every(Number.isFinite)).toBe(true);

    geometry.dispose();
  });

  it("maps measured ML and error fields onto the blade without altering geometry coordinates", () => {
    const field = measuredField();
    const mlGeometry = createTurbineBladeGeometry(0, field, "ml");
    const errorGeometry = createTurbineBladeGeometry(0, field, "error");
    const positions = mlGeometry.getAttribute("position");
    const errorPositions = errorGeometry.getAttribute("position");

    expect(Array.from(positions.array)).toEqual(Array.from(errorPositions.array));
    expect(Array.from(mlGeometry.getAttribute("color").array)).not.toEqual(
      Array.from(errorGeometry.getAttribute("color").array),
    );

    mlGeometry.dispose();
    errorGeometry.dispose();
  });
});
