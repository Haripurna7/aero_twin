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
import { Activity, Database, Layers3 } from "lucide-react";
import { ArtifactPanel, type AsyncValue } from "./ArtifactPanel";
import { MetricCard } from "./MetricCard";
import type {
  DistributionMetric,
  ModelName,
  PredictionErrorDistributionArtifact,
} from "../types/artifacts";

interface PredictionErrorSectionProps {
  state: AsyncValue<PredictionErrorDistributionArtifact>;
  onRetry: () => void;
}

const QUANTILES: {
  key: DistributionMetric;
  label: string;
}[] = [
  { key: "median_absolute_error", label: "Median" },
  { key: "p90_absolute_error", label: "P90" },
  { key: "p95_absolute_error", label: "P95" },
  { key: "p99_absolute_error", label: "P99" },
  { key: "max_absolute_error", label: "Maximum" },
];

const MODEL_LABELS: Record<ModelName, string> = {
  baseline: "Baseline · Uniform",
  experiment_C_adaptive: "Experiment C · Adaptive",
};

const SEED_COLORS = ["#2563eb", "#e58a31", "#159788", "#8056d7", "#cf596b"];

function formatError(value: number): string {
  return value.toExponential(4);
}

export function PredictionErrorSection({
  state,
  onRetry,
}: PredictionErrorSectionProps) {
  const [selectedModel, setSelectedModel] = useState<ModelName>("baseline");

  return (
    <section className="content-section" id="prediction-errors">
      <div className="section-heading">
        <div>
          <span className="eyebrow">ABSOLUTE ERROR DISTRIBUTION</span>
          <h2>Prediction error distribution</h2>
          <p>Measured absolute-error quantiles from the shared analytical test set.</p>
        </div>
        <span className="source-chip">Static artifact · JSON</span>
      </div>
      <ArtifactPanel
        state={state}
        artifactName="prediction error distribution"
        onRetry={onRetry}
      >
        {(artifact) => {
          const rowsByQuantile = QUANTILES.map(({ key, label }) => {
            const row: Record<string, number | string> = {
              quantile: label,
            };
            for (const result of artifact.per_seed_results) {
              row[`seed_${result.seed}`] = result[selectedModel][key];
            }
            return row;
          });

          return (
            <>
              <div className="metric-grid three">
                <MetricCard
                  label="Independent test samples"
                  value={artifact.evaluation.samples.toLocaleString()}
                  detail={`Evaluation seed ${artifact.evaluation.seed}`}
                  icon={<Database size={18} />}
                  tone="blue"
                />
                <MetricCard
                  label="Training seeds"
                  value={String(artifact.training_seeds.length)}
                  detail={artifact.training_seeds.join(" · ")}
                  icon={<Layers3 size={18} />}
                  tone="violet"
                />
                <MetricCard
                  label="Compared models"
                  value={String(artifact.models.length)}
                  detail="Baseline and Experiment C"
                  icon={<Activity size={18} />}
                  tone="teal"
                />
              </div>

              <div className="distribution-controls panel">
                <label htmlFor="distribution-model">Model</label>
                <select
                  id="distribution-model"
                  value={selectedModel}
                  onChange={(event) =>
                    setSelectedModel(event.target.value as ModelName)
                  }
                >
                  {artifact.models.map((model) => (
                    <option key={model} value={model}>
                      {MODEL_LABELS[model]}
                    </option>
                  ))}
                </select>
                <span className="distribution-measured-tag">
                  Measured per-seed values · no aggregate curve
                </span>
              </div>

              <div className="panel chart-panel distribution-chart-panel">
                <div className="panel-heading">
                  <div>
                    <h3>{MODEL_LABELS[selectedModel]} · absolute-error quantiles</h3>
                    <p>Each line is one recorded training seed, evaluated on the shared test set.</p>
                  </div>
                  <span className="source-chip">{artifact.reference}</span>
                </div>
                <div className="chart-wrap distribution-chart">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={rowsByQuantile}
                      margin={{ top: 12, right: 18, left: 8, bottom: 8 }}
                    >
                      <CartesianGrid stroke="#e9eef5" vertical={false} />
                      <XAxis
                        dataKey="quantile"
                        tickLine={false}
                        axisLine={false}
                        tick={{ fill: "#718096", fontSize: 10 }}
                        label={{
                          value: "Absolute-error quantile",
                          position: "insideBottom",
                          offset: -3,
                          fill: "#8490a2",
                          fontSize: 10,
                        }}
                      />
                      <YAxis
                        tickLine={false}
                        axisLine={false}
                        tick={{ fill: "#718096", fontSize: 9 }}
                        tickFormatter={(value) => Number(value).toExponential(1)}
                        label={{
                          value: "Absolute error",
                          angle: -90,
                          position: "insideLeft",
                          fill: "#8490a2",
                          fontSize: 10,
                        }}
                      />
                      <Tooltip
                        labelFormatter={(value) => `Quantile: ${value}`}
                        formatter={(value, name) => [
                          formatError(Number(value)),
                          name,
                        ]}
                      />
                      {artifact.training_seeds.map((seed, index) => (
                        <Line
                          key={seed}
                          type="monotone"
                          dataKey={`seed_${seed}`}
                          name={`Seed ${seed}`}
                          stroke={SEED_COLORS[index % SEED_COLORS.length]}
                          strokeWidth={2}
                          dot={{ r: 3 }}
                          activeDot={{ r: 5 }}
                          isAnimationActive={false}
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <div className="distribution-legend">
                  {artifact.training_seeds.map((seed, index) => (
                    <span key={seed}>
                      <i style={{ backgroundColor: SEED_COLORS[index % SEED_COLORS.length] }} />
                      Seed {seed}
                    </span>
                  ))}
                </div>
              </div>

              <div className="panel table-panel distribution-table-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Measured values by training seed</h3>
                    <p>Absolute-error quantiles for {MODEL_LABELS[selectedModel]}.</p>
                  </div>
                </div>
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>TRAINING SEED</th>
                        {QUANTILES.map(({ label }) => (
                          <th key={label}>{label.toUpperCase()}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {artifact.per_seed_results.map((result) => (
                        <tr key={result.seed}>
                          <td>{result.seed}</td>
                          {QUANTILES.map(({ key }) => (
                            <td key={key}>
                              {formatError(result[selectedModel][key])}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="panel-footnote">
                  Values are measured per-seed quantiles; this artifact contains no aggregate mean or standard deviation.
                </p>
              </div>
            </>
          );
        }}
      </ArtifactPanel>
    </section>
  );
}
