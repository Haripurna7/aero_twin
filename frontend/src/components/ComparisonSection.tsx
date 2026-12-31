import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, Layers3, Target } from "lucide-react";
import { ArtifactPanel, type AsyncValue } from "./ArtifactPanel";
import { MetricCard } from "./MetricCard";
import type { ModelComparisonArtifact } from "../types/artifacts";

interface ComparisonSectionProps {
  state: AsyncValue<ModelComparisonArtifact>;
  onRetry: () => void;
}

const MODEL_LABELS: Record<string, string> = {
  baseline: "Baseline",
  experiment_A: "Experiment A",
  experiment_B: "Experiment B",
  experiment_C_adaptive: "Experiment C · Adaptive",
};

const COLORS = ["#2563eb", "#7c3aed", "#f59e0b", "#0891b2"];

function formatMetric(value: number): string {
  return value.toFixed(5);
}

export function ComparisonSection({ state, onRetry }: ComparisonSectionProps) {
  return (
    <section className="content-section" id="comparison">
      <div className="section-heading">
        <div>
          <span className="eyebrow">MODEL EVALUATION</span>
          <h2>Model comparison</h2>
          <p>Independent analytical test-set performance across trained configurations.</p>
        </div>
        <span className="source-chip">Static artifact · JSON</span>
      </div>
      <ArtifactPanel
        state={state}
        artifactName="model comparison"
        onRetry={onRetry}
      >
        {(artifact) => {
          const chartData = artifact.models.map((model) => ({
            name: MODEL_LABELS[model.model] ?? model.model,
            MAE: model.independent_prediction_metrics.mae,
            RMSE: model.independent_prediction_metrics.rmse,
          }));

          return (
            <>
              <div className="metric-grid three">
                <MetricCard
                  label="Configurations"
                  value={String(artifact.models.length)}
                  detail="Models evaluated"
                  icon={<Layers3 size={18} />}
                  tone="blue"
                />
                <MetricCard
                  label="Independent samples"
                  value={artifact.evaluation_samples.toLocaleString()}
                  detail={`Evaluation seed ${artifact.evaluation_seed}`}
                  icon={<Target size={18} />}
                  tone="violet"
                />
                <MetricCard
                  label="Evaluation reference"
                  value="Analytical"
                  detail="Heat-equation solution"
                  icon={<Activity size={18} />}
                  tone="teal"
                />
              </div>

              <div className="panel chart-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Independent prediction error</h3>
                    <p>Lower values indicate smaller prediction errors.</p>
                  </div>
                  <div className="legend-inline">
                    <span><i className="legend-dot blue" />MAE</span>
                    <span><i className="legend-dot violet" />RMSE</span>
                  </div>
                </div>
                <div className="chart-wrap comparison-chart">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData} margin={{ top: 12, right: 12, left: 0, bottom: 8 }}>
                      <CartesianGrid stroke="#e9eef5" vertical={false} />
                      <XAxis dataKey="name" tickLine={false} axisLine={false} tick={{ fill: "#718096", fontSize: 12 }} />
                      <YAxis tickLine={false} axisLine={false} tick={{ fill: "#718096", fontSize: 12 }} />
                      <Tooltip formatter={(value) => Number(value).toFixed(5)} />
                      <Bar dataKey="MAE" fill="#2563eb" radius={[5, 5, 0, 0]} />
                      <Bar dataKey="RMSE" fill="#8b5cf6" radius={[5, 5, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="panel table-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Measured metrics</h3>
                    <p>{artifact.evaluation_reference} · {artifact.evaluation_samples.toLocaleString()} samples</p>
                  </div>
                </div>
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Configuration</th>
                        <th>MAE <span className="unit">(↓)</span></th>
                        <th>RMSE <span className="unit">(↓)</span></th>
                        <th>Validation loss</th>
                        <th>Seed</th>
                      </tr>
                    </thead>
                    <tbody>
                      {artifact.models.map((model, index) => (
                        <tr key={model.model}>
                          <td>
                            <span className="model-name">
                              <i className="legend-dot" style={{ backgroundColor: COLORS[index % COLORS.length] }} />
                              {MODEL_LABELS[model.model] ?? model.model}
                            </span>
                          </td>
                          <td>{formatMetric(model.independent_prediction_metrics.mae)}</td>
                          <td>{formatMetric(model.independent_prediction_metrics.rmse)}</td>
                          <td>{formatMetric(model.training_metrics.final_validation_loss)}</td>
                          <td>{model.training_seed}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="panel-footnote">
                  {artifact.models[0]?.epochs} configured optimizer updates · {artifact.models[0]?.dataset_samples.toLocaleString()} training dataset samples
                </div>
              </div>
            </>
          );
        }}
      </ArtifactPanel>
    </section>
  );
}
