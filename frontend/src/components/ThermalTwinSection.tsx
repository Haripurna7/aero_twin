import { useEffect, useMemo, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { Activity, Pause, Play, RotateCcw } from "lucide-react";
import * as THREE from "three";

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

function CubeField({ time }: { time: number }) {
  const cells = useMemo(() => {
    const items = [];
    for (let x = 0; x < GRID_SIZE; x += 1) {
      for (let y = 0; y < GRID_SIZE; y += 1) {
        for (let z = 0; z < GRID_SIZE; z += 1) {
          const cx = (x + 0.5) / GRID_SIZE;
          const cy = (y + 0.5) / GRID_SIZE;
          const cz = (z + 0.5) / GRID_SIZE;
          const temperature = temperatureAt(cx, cy, cz, time);
          const normalized = Math.max(0, Math.min(1, (temperature - 300) / 100));
          const color = new THREE.Color().setHSL(
            0.62 - normalized * 0.62,
            0.82,
            0.5,
          );
          items.push({
            position: [
              cx - 0.5,
              cy - 0.5,
              cz - 0.5,
            ] as [number, number, number],
            color,
            temperature,
          });
        }
      }
    }
    return items;
  }, [time]);

  return (
    <group>
      {cells.map((cell, index) => (
        <mesh key={index} position={cell.position}>
          <boxGeometry args={[0.17, 0.17, 0.17]} />
          <meshStandardMaterial
            color={cell.color}
            roughness={0.52}
            metalness={0.05}
            emissive={cell.color}
            emissiveIntensity={0.12}
          />
        </mesh>
      ))}
      <mesh position={[0, 0, 0]}>
        <boxGeometry args={[1.08, 1.08, 1.08]} />
        <meshBasicMaterial
          color="#90a4c3"
          wireframe
          transparent
          opacity={0.18}
        />
      </mesh>
    </group>
  );
}

export function ThermalTwinSection() {
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!playing) return;
    const interval = window.setInterval(() => {
      setTime((current) => (current >= 1 ? 0 : current + 0.01));
    }, 80);
    return () => window.clearInterval(interval);
  }, [playing]);

  const centerTemperature = temperatureAt(0.5, 0.5, 0.5, time);

  return (
    <section className="content-section" id="thermal-twin">
      <div className="section-heading">
        <div>
          <span className="eyebrow">LIVE 3D DIGITAL TWIN</span>
          <h2>Transient thermal field</h2>
          <p>Analytical 3D heat-conduction solution rendered across the unit cube.</p>
        </div>
        <span className="availability-chip">
          <span className="availability-dot" />
          WebGL foundation
        </span>
      </div>

      <div className="thermal-twin-grid">
        <div className="panel thermal-canvas-panel">
          <Canvas
            camera={{ position: [1.55, 1.25, 1.55], fov: 38 }}
            dpr={[1, 1.5]}
            gl={{ antialias: true }}
          >
            <ambientLight intensity={1.1} />
            <directionalLight position={[2, 3, 2]} intensity={1.4} />
            <pointLight position={[-2, -1, 2]} intensity={0.7} color="#91b7ff" />
            <CubeField time={time} />
            <OrbitControls
              makeDefault
              enablePan={false}
              minDistance={1.2}
              maxDistance={3.5}
              autoRotate={!playing}
              autoRotateSpeed={0.55}
            />
          </Canvas>
          <div className="thermal-canvas-hint">Drag to orbit · Scroll to zoom</div>
        </div>

        <aside className="panel thermal-controls-panel">
          <div className="panel-heading">
            <div>
              <h3>Simulation controls</h3>
              <p>Dimensionless time and analytical temperature</p>
            </div>
            <Activity size={18} />
          </div>
          <div className="thermal-time-readout">
            <span>CENTER TEMPERATURE</span>
            <strong>{centerTemperature.toFixed(2)} K</strong>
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
          <div className="thermal-scale">
            <span>300 K</span>
            <i />
            <span>400 K</span>
          </div>
        </aside>
      </div>
    </section>
  );
}
