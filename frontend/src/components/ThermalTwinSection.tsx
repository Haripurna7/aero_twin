import { useEffect, useMemo, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { Activity, Pause, Play, RotateCcw } from "lucide-react";
import { DoubleSide } from "three";
import {
  loadThermalField,
  ArtifactLoadError,
} from "../services/artifactService";
import type { ThermalFieldArtifact, ThermalFieldSlice } from "../types/artifacts";
import { createTurbineBladeGeometry } from "./turbineBladeGeometry";

const DIFFUSION = 0.0030232183166720413;
const GRID_SIZE = 5;

function temperatureAt(x: number, y: number, z: number, time: number) {
  const normalized =
    Math.sin(Math.PI * x) *
    Math.sin(Math.PI * y) *
    Math.sin(Math.PI * z) *
    Math.exp(-3 * Math.PI * Math.PI * DIFFUSION * time);
  return 300 + 100 * normalized;
}

function TurbineBlade({
  time,
  field,
  mode,
}: {
  time: number;
  field?: ThermalFieldArtifact;
  mode: "analytical" | "ml" | "error";
}) {
  const geometry = useMemo(
    () => createTurbineBladeGeometry(time, field, mode),
    [time, field, mode],
  );
  useEffect(() => () => geometry.dispose(), [geometry]);

  return (
    <group position={[0, -0.75, 0]} rotation={[0, 0.16, 0]}>
      <mesh geometry={geometry} castShadow receiveShadow>
        <meshStandardMaterial
          vertexColors
          roughness={0.34}
          metalness={0.28}
          side={DoubleSide}
          emissive="#ffffff"
          emissiveIntensity={0.08}
        />
      </mesh>
      <mesh position={[0.02, -0.035, 0]} castShadow receiveShadow>
        <boxGeometry args={[0.62, 0.09, 0.26]} />
        <meshStandardMaterial color="#596b80" metalness={0.64} roughness={0.3} />
      </mesh>
    </group>
  );
}

export function ThermalTwinSection() {
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [mode, setMode] = useState<"analytical" | "ml" | "error">("analytical");
  const [field, setField] = useState<ThermalFieldArtifact>();
  const [fieldError, setFieldError] = useState<string>();

  useEffect(() => {
    let active = true;
    void loadThermalField()
      .then((artifact) => {
        if (active) setField(artifact);
      })
      .catch((error: unknown) => {
        if (!active) return;
        setFieldError(
          error instanceof ArtifactLoadError
            ? error.message
            : "The measured thermal field could not be loaded.",
        );
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!playing) return;
    const interval = window.setInterval(() => {
      setTime((current) => (current >= 1 ? 0 : current + 0.01));
    }, 80);
    return () => window.clearInterval(interval);
  }, [playing]);

  const centerTemperature = temperatureAt(0.5, 0.5, 0.5, time);
  const nearestSlice = field?.time_slices.reduce<ThermalFieldSlice | undefined>(
    (nearest, candidate) =>
      !nearest || Math.abs(candidate.time - time) < Math.abs(nearest.time - time)
        ? candidate
        : nearest,
    undefined,
  );
  const centerIndex = (2 * GRID_SIZE + 2) * GRID_SIZE + 2;
  const centerValue =
    mode === "ml"
      ? nearestSlice?.ml_temperature_k[centerIndex]
      : mode === "error"
        ? nearestSlice?.absolute_error_k[centerIndex]
        : undefined;

  return (
    <section className="content-section" id="thermal-twin">
      <div className="section-heading">
        <div>
          <span className="eyebrow">LIVE 3D DIGITAL TWIN</span>
          <h2>Turbine blade thermal field</h2>
          <p>Analytical and ML temperature fields mapped onto a parametric twisted airfoil blade.</p>
        </div>
        <span className="availability-chip">
          <span className="availability-dot" />
          Parametric blade
        </span>
      </div>

      <div className="thermal-twin-grid">
        <div className="panel thermal-canvas-panel">
          <Canvas
            camera={{ position: [2.5, 1.4, 1.65], fov: 38 }}
            dpr={[1, 1.5]}
            gl={{ antialias: true }}
          >
            <ambientLight intensity={1.1} />
            <directionalLight position={[2, 3, 2]} intensity={1.4} />
            <pointLight position={[-2, -1, 2]} intensity={0.7} color="#91b7ff" />
            <TurbineBlade time={time} field={field} mode={mode} />
            <OrbitControls
              makeDefault
              enablePan={false}
              minDistance={1.2}
              maxDistance={4.5}
              autoRotate={!playing}
              autoRotateSpeed={0.55}
            />
          </Canvas>
          <div className="thermal-canvas-hint">Parametric airfoil · drag to orbit · scroll to zoom</div>
        </div>

        <aside className="panel thermal-controls-panel">
          <div className="panel-heading">
            <div>
              <h3>Simulation controls</h3>
              <p>Dimensionless time and analytical temperature</p>
            </div>
            <Activity size={18} />
          </div>
          <label className="thermal-mode">
            <span>Temperature field</span>
            <select
              aria-label="Temperature field"
              value={mode}
              onChange={(event) =>
                setMode(event.target.value as "analytical" | "ml" | "error")
              }
            >
              <option value="analytical">Analytical</option>
              <option value="ml" disabled={!field}>ML prediction</option>
              <option value="error" disabled={!field}>Absolute error</option>
            </select>
          </label>
          <div className="thermal-time-readout">
            <span>{mode === "error" ? "CENTER ERROR" : "CENTER TEMPERATURE"}</span>
            <strong>
              {(centerValue ?? centerTemperature).toFixed(2)}
              {mode === "error" ? " K" : " K"}
            </strong>
            <small>Normalized time τ = {time.toFixed(2)}</small>
          </div>
          <label className="thermal-range">
            <span>Time τ</span>
            <input
              aria-label="Normalized time"
              type="range"
              min="0"
              max="1"
              step="0.01"
              value={time}
              onChange={(event) => setTime(Number(event.target.value))}
            />
          </label>
          <div className="thermal-control-actions">
            <button type="button" onClick={() => setPlaying((value) => !value)}>
              {playing ? <Pause size={15} /> : <Play size={15} />}
              {playing ? "Pause" : "Play"}
            </button>
            <button
              type="button"
              onClick={() => {
                setPlaying(false);
                setTime(0);
              }}
            >
              <RotateCcw size={15} />
              Reset
            </button>
          </div>
          <div className="thermal-equation">
            <span>GOVERNING EQUATION</span>
            <code>uτ − D∇²u = 0</code>
            <small>D = {DIFFUSION.toFixed(10)}</small>
          </div>
          {field ? (
            <div className="thermal-field-status">
              <span>MEASURED FIELD</span>
              <strong>MAE {field.comparison_metrics.mae.toFixed(5)}</strong>
              <small>
                R² {field.comparison_metrics.r2?.toFixed(4) ?? "N/A"} ·
                Inference {field.inference.average_milliseconds.toFixed(3)} ms
              </small>
            </div>
          ) : fieldError ? (
            <div className="thermal-field-status thermal-field-error">
              <span>ML FIELD UNAVAILABLE</span>
              <small>{fieldError}</small>
            </div>
          ) : (
            <div className="thermal-field-status">
              <span>LOADING MEASURED FIELD</span>
            </div>
          )}
          <div className="thermal-scale">
            <span>{mode === "error" ? "0 K" : "300 K"}</span>
            <i />
            <span>{mode === "error" ? "20 K" : "400 K"}</span>
          </div>
          <p className="thermal-geometry-note">
            Parametric visualization only. The current heat solution is the normalized benchmark mapped to the blade surface; it is not a CAD-specific turbine simulation.
          </p>
        </aside>
      </div>
    </section>
  );
}
