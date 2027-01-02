import { useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, Radio, RotateCcw, SlidersHorizontal } from "lucide-react";
import { ArtifactPanel, type AsyncValue } from "./ArtifactPanel";
import type { InverseAnalysisArtifact } from "../types/artifacts";

export function InverseAnalysisSection({
  state,
  onRetry,
}: {
  state: AsyncValue<InverseAnalysisArtifact>;
  onRetry: () => void;
}) {
  const [sensorLimit, setSensorLimit] = useState(12);

  return (
    <section className="content-section" id="inverse-analysis">
      <div className="section-heading">
        <div>
          <span className="eyebrow">WEEK 3 · INVERSE SOLVING</span>
          <h2>Sensor-driven thermal recovery</h2>
          <p>Recover diffusion and conductivity from measured mock sensor temperatures.</p>
        </div>
      </div>

      <ArtifactPanel
        state={state}
        artifactName="inverse thermal analysis"
        onRetry={onRetry}
      >
        {(artifact) => {
          const recovery = artifact.recovery;
          const physical = artifact.physical_parameters;
          const lossData = artifact.loss_history.map((loss, index) => ({
            update: index + 1,
            loss,
          }));
          const visibleSensors = artifact.sensors.slice(0, sensorLimit);

          return (
            <>
              <div className="metric-grid three inverse-metrics">
                <div className="metric-card inverse-metric-card">
                  <div className="metric-card-top">
                    <span className="metric-card-label">Recovered diffusion D</span>
                    <span className="metric-card-icon tone-blue"><Activity size={18} /></span>
                  </div>
                  <strong className="metric-card-value">
                    {recovery.estimated_diffusion.toExponential(5)}
                  </strong>
                  <span className="metric-card-detail">
                    True {recovery.true_diffusion.toExponential(5)} · Error {(recovery.diffusion_relative_error * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="metric-card inverse-metric-card">
                  <div className="metric-card-top">
                    <span className="metric-card-label">Estimated conductivity k</span>
                    <span className="metric-card-icon tone-teal"><SlidersHorizontal size={18} /></span>
                  </div>
                  <strong className="metric-card-value">
                    {physical.estimated_conductivity.toFixed(4)} W/m·K
                  </strong>
                  <span className="metric-card-detail">
                    True {physical.true_conductivity.toFixed(4)} · {(physical.conductivity_relative_error * 100).toFixed(2)}% error
                  </span>
                </div>
                <div className="metric-card inverse-metric-card">
                  <div className="metric-card-top">
                    <span className="metric-card-label">Bootstrap uncertainty</span>
                    <span className="metric-card-icon tone-violet"><Radio size={18} /></span>
                  </div>
                  <strong className="metric-card-value">
                    ±{recovery.uncertainty_std.toExponential(3)}
                  </strong>
                  <span className="metric-card-detail">
                    {recovery.bootstrap_samples} resamples · MAE {recovery.sensor_mae.toFixed(5)}
                  </span>
                </div>
              </div>

              <div className="inverse-grid">
                <div className="panel inverse-loss-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Inverse convergence</h3>
                      <p>Least-squares loss over differentiable diffusion fitting</p>
                    </div>
                  </div>
                  <div className="inverse-chart">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={lossData} margin={{ top: 12, right: 12, left: 0, bottom: 4 }}>
                        <CartesianGrid stroke="#edf1f6" strokeDasharray="3 3" />
                        <XAxis dataKey="update" tick={{ fontSize: 9 }} />
                        <YAxis tick={{ fontSize: 9 }} />
                        <Tooltip />
                        <Line
                          type="monotone"
                          dataKey="loss"
                          stroke="#3972ce"
                          strokeWidth={2}
                          dot={false}
                          isAnimationActive={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <aside className="panel inverse-method-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Recovery method</h3>
                      <p>Measured mock sensor evaluation</p>
                    </div>
                    <RotateCcw size={17} />
                  </div>
                  <dl className="inverse-details">
                    <div><dt>Sensors</dt><dd>{recovery.sensor_count}</dd></div>
                    <div><dt>Noise σ</dt><dd>{recovery.noise_std_normalized}</dd></div>
                    <div><dt>Iterations</dt><dd>{recovery.iterations}</dd></div>
                    <div><dt>Sensor RMSE</dt><dd>{recovery.sensor_rmse.toFixed(6)}</dd></div>
                    <div><dt>Seed</dt><dd>{recovery.seed}</dd></div>
                  </dl>
                  <p className="inverse-confidence">
                    {recovery.confidence_style}.
                  </p>
                </aside>
              </div>

              <div className="panel inverse-sensor-panel">
                <div className="panel-heading inverse-sensor-heading">
                  <div>
                    <h3>Mock sensor measurements</h3>
                    <p>Observed temperatures include reproducible measurement noise</p>
                  </div>
                  <label>
                    Visible sensors
                    <select
                      aria-label="Visible sensor count"
                      value={sensorLimit}
                      onChange={(event) => setSensorLimit(Number(event.target.value))}
                    >
                      {[8, 12, 24, 64].map((limit) => (
                        <option value={limit} key={limit}>{limit}</option>
                      ))}
                    </select>
                  </label>
                </div>
                <div className="inverse-table-wrap">
                  <table className="data-table inverse-table">
                    <thead>
                      <tr>
                        <th>Sensor</th>
                        <th>X</th>
                        <th>Y</th>
                        <th>Z</th>
                        <th>τ</th>
                        <th>Clean u</th>
                        <th>Observed u</th>
                      </tr>
                    </thead>
                    <tbody>
                      {visibleSensors.map((sensor) => (
                        <tr key={sensor.sensor_id}>
                          <td>{sensor.sensor_id}</td>
                          <td>{sensor.x.toFixed(3)}</td>
                          <td>{sensor.y.toFixed(3)}</td>
                          <td>{sensor.z.toFixed(3)}</td>
                          <td>{sensor.tau.toFixed(3)}</td>
                          <td>{sensor.clean_temperature.toFixed(5)}</td>
                          <td>{sensor.observed_temperature.toFixed(5)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          );
        }}
      </ArtifactPanel>
    </section>
  );
}
