import * as THREE from "three";
import type { ThermalFieldArtifact, ThermalFieldSlice } from "../types/artifacts";

const SPAN_SEGMENTS = 32;
const CHORD_SEGMENTS = 48;
const GRID_SIZE = 5;

type FieldMode = "analytical" | "ml" | "error";

function analyticalTemperature(x: number, y: number, z: number, time: number) {
  const normalized =
    Math.sin(Math.PI * x) *
    Math.sin(Math.PI * y) *
    Math.sin(Math.PI * z) *
    Math.exp(-3 * Math.PI * Math.PI * 0.0030232183166720413 * time);
  return 300 + 100 * normalized;
}

function getNearestSlice(
  field: ThermalFieldArtifact | undefined,
  time: number,
): ThermalFieldSlice | undefined {
  return field?.time_slices.reduce<ThermalFieldSlice | undefined>(
    (nearest, candidate) =>
      !nearest || Math.abs(candidate.time - time) < Math.abs(nearest.time - time)
        ? candidate
        : nearest,
    undefined,
  );
}

function interpolateField(
  values: number[],
  x: number,
  y: number,
  z: number,
): number {
  const coordinates = [x, y, z].map((coordinate) => {
    const scaled = Math.max(0, Math.min(1, coordinate)) * (GRID_SIZE - 1);
    const lower = Math.floor(scaled);
    return {
      lower,
      upper: Math.min(GRID_SIZE - 1, lower + 1),
      fraction: scaled - lower,
    };
  });
  let value = 0;
  for (let dx = 0; dx <= 1; dx += 1) {
    for (let dy = 0; dy <= 1; dy += 1) {
      for (let dz = 0; dz <= 1; dz += 1) {
        const xIndex = dx ? coordinates[0].upper : coordinates[0].lower;
        const yIndex = dy ? coordinates[1].upper : coordinates[1].lower;
        const zIndex = dz ? coordinates[2].upper : coordinates[2].lower;
        const weight =
          (dx ? coordinates[0].fraction : 1 - coordinates[0].fraction) *
          (dy ? coordinates[1].fraction : 1 - coordinates[1].fraction) *
          (dz ? coordinates[2].fraction : 1 - coordinates[2].fraction);
        value += values[(xIndex * GRID_SIZE + yIndex) * GRID_SIZE + zIndex] * weight;
      }
    }
  }
  return value;
}

function vertexTemperature(
  x: number,
  y: number,
  z: number,
  time: number,
  mode: FieldMode,
  slice: ThermalFieldSlice | undefined,
) {
  if (mode === "analytical" || !slice) {
    return analyticalTemperature(x, y, z, time);
  }
  if (mode === "ml") {
    return interpolateField(slice.ml_temperature_k, x, y, z);
  }
  return interpolateField(slice.absolute_error_k, x, y, z);
}

function fieldColor(value: number, mode: FieldMode) {
  const normalized =
    mode === "error"
      ? Math.max(0, Math.min(1, value / 20))
      : Math.max(0, Math.min(1, (value - 300) / 100));
  return new THREE.Color().setHSL(0.62 - normalized * 0.62, 0.82, 0.5);
}

function airfoilThickness(chord: number) {
  if (chord <= 0 || chord >= 1) return 0;
  const profile =
    5 *
    0.12 *
    (0.2969 * Math.sqrt(chord) -
      0.126 * chord -
      0.3516 * chord ** 2 +
      0.2843 * chord ** 3 -
      0.1015 * chord ** 4);
  return Math.max(0, profile);
}

function bladePoint(chord: number, span: number, surface: -1 | 1) {
  const thickness = airfoilThickness(chord);
  const chordWidth = 0.78 - 0.27 * span;
  const sweep = 0.28 * span ** 1.4;
  const twist = (span * 34 * Math.PI) / 180;
  const localChord = (chord - 0.42) * chordWidth;
  const localThickness = surface * thickness * 1.35;
  const x = localChord * Math.cos(twist) + localThickness * Math.sin(twist);
  const z = -localChord * Math.sin(twist) + localThickness * Math.cos(twist);
  return [x + sweep, span * 1.55, z] as const;
}

export function createTurbineBladeGeometry(
  time: number,
  field: ThermalFieldArtifact | undefined,
  mode: FieldMode,
) {
  const slice = getNearestSlice(field, time);
  const rowLength = CHORD_SEGMENTS + 1;
  const sideLength = (SPAN_SEGMENTS + 1) * rowLength;
  const positions = new Float32Array(sideLength * 2 * 3);
  const colors = new Float32Array(sideLength * 2 * 3);
  const indices: number[] = [];

  for (let surfaceIndex = 0; surfaceIndex < 2; surfaceIndex += 1) {
    const surface = surfaceIndex === 0 ? 1 : -1;
    const surfaceOffset = surfaceIndex * sideLength;
    for (let spanIndex = 0; spanIndex <= SPAN_SEGMENTS; spanIndex += 1) {
      const span = spanIndex / SPAN_SEGMENTS;
      for (let chordIndex = 0; chordIndex <= CHORD_SEGMENTS; chordIndex += 1) {
        const chord = chordIndex / CHORD_SEGMENTS;
        const vertexIndex = surfaceOffset + spanIndex * rowLength + chordIndex;
        const point = bladePoint(chord, span, surface);
        const offset = vertexIndex * 3;
        positions[offset] = point[0];
        positions[offset + 1] = point[1];
        positions[offset + 2] = point[2];

        const temperature = vertexTemperature(
          chord,
          0.5,
          span,
          time,
          mode,
          slice,
        );
        const color = fieldColor(temperature, mode);
        colors[offset] = color.r;
        colors[offset + 1] = color.g;
        colors[offset + 2] = color.b;

        if (spanIndex < SPAN_SEGMENTS && chordIndex < CHORD_SEGMENTS) {
          const current = vertexIndex;
          const nextChord = current + 1;
          const nextSpan = current + rowLength;
          const nextBoth = nextSpan + 1;
          if (surfaceIndex === 0) {
            indices.push(current, nextSpan, nextChord, nextChord, nextSpan, nextBoth);
          } else {
            indices.push(current, nextChord, nextSpan, nextChord, nextBoth, nextSpan);
          }
        }
      }
    }
  }

  for (let spanIndex = 0; spanIndex < SPAN_SEGMENTS; spanIndex += 1) {
    for (const chordIndex of [0, CHORD_SEGMENTS]) {
      const top = spanIndex * rowLength + chordIndex;
      const topNext = top + rowLength;
      const bottom = sideLength + top;
      const bottomNext = sideLength + topNext;
      indices.push(top, bottom, topNext, topNext, bottom, bottomNext);
    }
  }
  for (let chordIndex = 0; chordIndex < CHORD_SEGMENTS; chordIndex += 1) {
    for (const spanIndex of [0, SPAN_SEGMENTS]) {
      const top = spanIndex * rowLength + chordIndex;
      const bottom = sideLength + top;
      indices.push(top, top + 1, bottom, top + 1, bottom + 1, bottom);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}
