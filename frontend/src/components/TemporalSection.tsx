import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, Clock3, Database } from "lucide-react";
import { ArtifactPanel, type AsyncValue } from "./ArtifactPanel";
import { MetricCard } from "./MetricCard";
import type { ModelName, TemporalArtifact } from "../types/artifacts";

interface TemporalSectionProps {
  state: AsyncValue<TemporalArtifact>;
  onRetry: () => void;
}

const MODEL_LABELS: Record<ModelName, string> = {
  baseline: "Baseline · Uniform",
  experiment_C_adaptive: "Experiment C · Adaptive",
};

const MODEL_COLORS: Record<ModelName, string> = {
  baseline: "#2563eb",
  experiment_C_adaptive: "#f08c35",
};

export function TemporalSection({ state, onRetry }: TemporalSectionProps) {
  return (
    <section className="content-section" id="temporal">
      <div className="section-heading">
        <div>
          <span className="eyebrow">TIME-DEPENDENT EVALUATION</span>
          <h2>Temporal error analysis</h2>
          <p>Compare both models at the same normalized time points and spatial samples.</p>
        </div>
        <span className="source-chip">Static artifact · JSON</span>
      </div>
      <ArtifactPanel
        state={state}
        artifactName="temporal analysis"
        onRetry={onRetry}
      >
        {(artifact) => {
          const baseline = artifact.models.baseline.time_slices;
          const adaptive =
            artifact.models.experiment_C_adaptive.time_slices;
          const maeData = artifact.time_points.map((time, index) => ({
            time,
            baseline: baseline[index].mae,
            experiment_C_adaptive: adaptive[index].mae,
          }));
          const rmseData = artifact.time_points.map((time, index) => ({
            time,
            baseline: baseline[index].rmse,
            experiment_C_adaptive: adaptive[index].rmse,
          }));

          return (
            <>
              <div className="metric-grid three">
                <MetricCard
                  label="Time points"
                  value={String(artifact.time_points.length)}
                  detail={`${artifact.time_points[0].toFixed(1)}–${artifact.time_points[artifact.time_points.length - 1].toFixed(1)} normalized time`}
                  icon={<Clock3 size={18} />}
                  tone="blue"
                />
                <MetricCard
                  label="Spatial samples per time"
                  value={artifact.spatial_samples.toLocaleString()}
                  detail={`Shared coordinates · seed ${artifact.random_seed}`}
                  icon={<Database size={18} />}
                  tone="violet"
                />
                <MetricCard
                  label="Evaluation reference"
                  value="Analytical"
                  detail={artifact.evaluation_reference}
                  icon={<Activity size={18} />}
                  tone="teal"
                />
              </div>

              <div className="temporal-chart-grid">
                <div className="panel chart-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>MAE across time</h3>
                      <p>Mean absolute prediction error by normalized time.</p>
                    </div>
                  </div>
                  <div className="chart-wrap temporal-chart">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={maeData} margin={{ top: 12, right: 12, left: 0, bottom: 8 }}>
                        <CartesianGrid stroke="#e9eef5" vertical={false} />
                        <XAxis
                          dataKey="time"
                          type="number"
                          domain={[0, 1]}
                          ticks={artifact.time_points}
                          tickFormatter={(value) => Number(value).toFixed(1)}
                          tickLine={false}
                          axisLine={false}
                          tick={{ fill: "#718096", fontSize: 10 }}
                          label={{ value: "Normalized time (τ)", position: "insideBottom", offset: -3, fill: "#8490a2", fontSize: 10 }}
                        />
                        <YAxis tickLine={false} axisLine={false} tick={{ fill: "#718096", fontSize: 10 }} />
                        <Tooltip
                          labelFormatter={(value) => `Time τ = ${Number(value).toFixed(1)}`}
                          formatter={(value, name) => [
                            Number(value).toFixed(5),
                            name === "baseline" ? "Baseline" : "Experiment C",
                          ]}
                        />
                        <Line type="monotone" dataKey="baseline" name="baseline" stroke={MODEL_COLORS.baseline} strokeWidth={2.25} dot={{ r: 3.5 }} activeDot={{ r: 6 }} />
                        <Line type="monotone" dataKey="experiment_C_adaptive" name="experiment_C_adaptive" stroke={MODEL_COLORS.experiment_C_adaptive} strokeWidth={2.25} dot={{ r: 3.5 }} activeDot={{ r: 6 }} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="chart-legend">
                    {(["baseline", "experiment_C_adaptive"] as const).map((model) => (
                      <span key={model}><i className="legend-dot" style={{ backgroundColor: MODEL_COLORS[model] }} />{MODEL_LABELS[model]}</span>
                    ))}
                  </div>
                </div>

                <div className="panel chart-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>RMSE across time</h3>
                      <p>Root mean squared prediction error by normalized time.</p>
                    </div>
                  </div>
                  <div className="chart-wrap temporal-chart">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={rmseData} margin={{ top: 12, right: 12, left: 0, bottom: 8 }}>
                        <CartesianGrid stroke="#e9eef5" vertical={false} />
                        <XAxis
                          dataKey="time"
                          type="number"
                          domain={[0, 1]}
                          ticks={artifact.time_points}
                          tickFormatter={(value) => Number(value).toFixed(1)}
                          tickLine={false}
                          axisLine={false}
                          tick={{ fill: "#718096", fontSize: 10 }}
                          label={{ value: "Normalized time (τ)", position: "insideBottom", offset: -3, fill: "#8490a2", fontSize: 10 }}
                        />
                        <YAxis tickLine={false} axisLine={false} tick={{ fill: "#718096", fontSize: 10 }} />
                        <Tooltip
                          labelFormatter={(value) => `Time τ = ${Number(value).toFixed(1)}`}
                          formatter={(value, name) => [
                            Number(value).toFixed(5),
                            name === "baseline" ? "Baseline" : "Experiment C",
                          ]}
                        />
                        <Line type="monotone" dataKey="baseline" name="baseline" stroke={MODEL_COLORS.baseline} strokeWidth={2.25} dot={{ r: 3.5 }} activeDot={{ r: 6 }} />
                        <Line type="monotone" dataKey="experiment_C_adaptive" name="experiment_C_adaptive" stroke={MODEL_COLORS.experiment_C_adaptive} strokeWidth={2.25} dot={{ r: 3.5 }} activeDot={{ r: 6 }} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="chart-legend">
                    {(["baseline", "experiment_C_adaptive"] as const).map((model) => (
                      <span key={model}><i className="legend-dot" style={{ backgroundColor: MODEL_COLORS[model] }} />{MODEL_LABELS[model]}</span>
                    ))}
                  </div>
                </div>
              </div>
            </>
          );
        }}
      </ArtifactPanel>
    </section>
  );
}
