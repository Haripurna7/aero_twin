import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, Database, GitCompareArrows } from "lucide-react";
import { ArtifactPanel, type AsyncValue } from "./ArtifactPanel";
import { MetricCard } from "./MetricCard";
import {
  ROBUSTNESS_METRICS,
  type ModelName,
  type RobustnessArtifact,
  type RobustnessMetric,
} from "../types/artifacts";

interface RobustnessSectionProps {
  state: AsyncValue<RobustnessArtifact>;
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

const METRIC_LABELS: Record<RobustnessMetric, string> = {
  mae: "MAE",
  rmse: "RMSE",
  max_absolute_error: "Maximum error",
  relative_l2_error: "Relative L2",
  validation_loss: "Validation loss",
};

function formatMetric(value: number): string {
  return value.toFixed(5);
}

export function RobustnessSection({ state, onRetry }: RobustnessSectionProps) {
  return (
    <section className="content-section" id="robustness">
      <div className="section-heading">
        <div>
          <span className="eyebrow">MULTI-SEED EVALUATION</span>
          <h2>Robustness analysis</h2>
          <p>Compare run-to-run performance on the same independent test sample.</p>
        </div>
        <span className="source-chip">Static artifact · JSON</span>
      </div>
      <ArtifactPanel
        state={state}
        artifactName="robustness summary"
        onRetry={onRetry}
      >
        {(artifact) => {
          const chartData = artifact.training_seeds.map((seed) => {
            const row = artifact.per_seed_results.find((item) => item.seed === seed);
            return {
              seed: String(seed),
              baseline: row?.baseline.mae,
              experiment_C_adaptive: row?.experiment_C_adaptive.mae,
            };
          });

          return (
            <>
              <div className="metric-grid three">
                <MetricCard
                  label="Training seeds"
                  value={String(artifact.training_seeds.length)}
                  detail={artifact.training_seeds.join(" · ")}
                  icon={<GitCompareArrows size={18} />}
                  tone="blue"
                />
                <MetricCard
                  label="Independent test set"
                  value={artifact.evaluation.samples.toLocaleString()}
                  detail={`Evaluation seed ${artifact.evaluation.seed}`}
                  icon={<Database size={18} />}
                  tone="violet"
                />
                <MetricCard
                  label="Training updates"
                  value={String(artifact.training_configuration.epochs)}
                  detail="One sampled optimizer update per step"
                  icon={<Activity size={18} />}
                  tone="teal"
                />
              </div>

              <div className="panel chart-panel">
                <div className="panel-heading">
                  <div>
                    <h3>MAE across training seeds</h3>
                    <p>Each point is a completed model run; no values are estimated.</p>
                  </div>
                  <div className="legend-inline">
                    <span><i className="legend-dot blue" />Baseline</span>
                    <span><i className="legend-dot amber" />Experiment C</span>
                  </div>
                </div>
                <div className="chart-wrap robustness-chart">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData} margin={{ top: 14, right: 16, left: 0, bottom: 8 }}>
                      <CartesianGrid stroke="#e9eef5" vertical={false} />
                      <XAxis dataKey="seed" tickLine={false} axisLine={false} tick={{ fill: "#718096", fontSize: 12 }} />
                      <YAxis tickLine={false} axisLine={false} tick={{ fill: "#718096", fontSize: 12 }} />
                      <Tooltip formatter={(value) => Number(value).toFixed(5)} />
                      <Line type="monotone" dataKey="baseline" name="Baseline" stroke={MODEL_COLORS.baseline} strokeWidth={2.5} dot={{ r: 5 }} activeDot={{ r: 7 }} />
                      <Line type="monotone" dataKey="experiment_C_adaptive" name="Experiment C" stroke={MODEL_COLORS.experiment_C_adaptive} strokeWidth={2.5} dot={{ r: 5 }} activeDot={{ r: 7 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="panel table-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Aggregate statistics</h3>
                    <p>Mean ± sample standard deviation (ddof=1), computed across these seeds.</p>
                  </div>
                </div>
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Metric</th>
                        <th>{MODEL_LABELS.baseline}</th>
                        <th>{MODEL_LABELS.experiment_C_adaptive}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {ROBUSTNESS_METRICS.map((metric) => (
                        <tr key={metric}>
                          <td>{METRIC_LABELS[metric]}</td>
                          <td>
                            {formatMetric(artifact.aggregate_statistics.baseline[metric].mean)}
                            <span className="std-value"> ± {formatMetric(artifact.aggregate_statistics.baseline[metric].standard_deviation)}</span>
                          </td>
                          <td>
                            {formatMetric(artifact.aggregate_statistics.experiment_C_adaptive[metric].mean)}
                            <span className="std-value"> ± {formatMetric(artifact.aggregate_statistics.experiment_C_adaptive[metric].standard_deviation)}</span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="panel table-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Per-seed results</h3>
                    <p>Validation loss is from each run’s training history; other metrics use the shared independent evaluation set.</p>
                  </div>
                </div>
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Seed</th>
                        <th>Model</th>
                        <th>MAE</th>
                        <th>RMSE</th>
                        <th>Max error</th>
                        <th>Relative L2</th>
                        <th>Validation loss</th>
                      </tr>
                    </thead>
                    <tbody>
                      {artifact.per_seed_results.flatMap((row) =>
                        (["baseline", "experiment_C_adaptive"] as const).map((model) => (
                          <tr key={`${row.seed}-${model}`}>
                            <td>{row.seed}</td>
                            <td>
                              <span className="model-name">
                                <i className="legend-dot" style={{ backgroundColor: MODEL_COLORS[model] }} />
                                {MODEL_LABELS[model]}
                              </span>
                            </td>
                            {ROBUSTNESS_METRICS.map((metric) => (
                              <td key={metric}>{formatMetric(row[model][metric])}</td>
                            ))}
                          </tr>
                        )),
                      )}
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
