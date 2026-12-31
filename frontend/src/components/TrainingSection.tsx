import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, CheckCircle2, Database, Gauge } from "lucide-react";
import { ArtifactPanel, type AsyncValue } from "./ArtifactPanel";
import { MetricCard } from "./MetricCard";
import type {
  TrainingHistoryArtifact,
  TrainingLossRecord,
} from "../types/artifacts";

interface TrainingSectionProps {
  state: AsyncValue<TrainingHistoryArtifact>;
  onRetry: () => void;
}

const LOSS_SERIES: {
  key: keyof Omit<TrainingLossRecord, "update">;
  label: string;
  color: string;
}[] = [
  { key: "total_loss", label: "Total", color: "#2563eb" },
  { key: "data_loss", label: "Data", color: "#7c55d9" },
  { key: "pde_loss", label: "PDE", color: "#e58a31" },
  { key: "initial_condition_loss", label: "Initial condition", color: "#159788" },
  { key: "boundary_condition_loss", label: "Boundary condition", color: "#cf596b" },
  { key: "validation_loss", label: "Validation", color: "#64748b" },
];

export function TrainingSection({ state, onRetry }: TrainingSectionProps) {
  return (
    <section className="content-section" id="training">
      <div className="section-heading">
        <div>
          <span className="eyebrow">BASELINE OPTIMIZATION</span>
          <h2>Training and evaluation</h2>
          <p>Recorded optimization losses and validation loss from the baseline run.</p>
        </div>
        <span className="source-chip">Static artifact · JSON</span>
      </div>
      <ArtifactPanel
        state={state}
        artifactName="baseline training history"
        onRetry={onRetry}
      >
        {(artifact) => {
          const final = artifact.loss_history[artifact.loss_history.length - 1];
          return (
            <>
              <div className="metric-grid four">
                <MetricCard
                  label="Optimizer updates"
                  value={artifact.training.optimizer_updates.toLocaleString()}
                  detail={`${artifact.training.configured_epochs} configured epochs`}
                  icon={<Activity size={18} />}
                  tone="blue"
                />
                <MetricCard
                  label="Training samples"
                  value={artifact.training.training_samples.toLocaleString()}
                  detail={`Seed ${artifact.training.training_random_seed}`}
                  icon={<Database size={18} />}
                  tone="violet"
                />
                <MetricCard
                  label="Validation samples"
                  value={artifact.training.validation_samples.toLocaleString()}
                  detail="Held-out baseline split"
                  icon={<CheckCircle2 size={18} />}
                  tone="teal"
                />
                <MetricCard
                  label="Final validation loss"
                  value={final.validation_loss.toExponential(3)}
                  detail={`Update ${final.update}`}
                  icon={<Gauge size={18} />}
                  tone="amber"
                />
              </div>

              <div className="panel chart-panel training-chart-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Baseline loss history</h3>
                    <p>All recorded losses by optimizer update; lower values indicate smaller loss.</p>
                  </div>
                </div>
                <div className="chart-wrap training-chart">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={artifact.loss_history}
                      margin={{ top: 12, right: 18, left: 8, bottom: 12 }}
                    >
                      <CartesianGrid stroke="#e9eef5" vertical={false} />
                      <XAxis
                        dataKey="update"
                        type="number"
                        domain={["dataMin", "dataMax"]}
                        tickLine={false}
                        axisLine={false}
                        tick={{ fill: "#718096", fontSize: 10 }}
                        label={{
                          value: "Optimizer update",
                          position: "insideBottom",
                          offset: -3,
                          fill: "#8490a2",
                          fontSize: 10,
                        }}
                      />
                      <YAxis
                        tickLine={false}
                        axisLine={false}
                        tick={{ fill: "#718096", fontSize: 10 }}
                        tickFormatter={(value) => Number(value).toExponential(1)}
                        label={{
                          value: "Loss",
                          angle: -90,
                          position: "insideLeft",
                          fill: "#8490a2",
                          fontSize: 10,
                        }}
                      />
                      <Tooltip
                        labelFormatter={(value) => `Optimizer update ${value}`}
                        formatter={(value, name) => [
                          Number(value).toExponential(5),
                          name,
                        ]}
                      />
                      {LOSS_SERIES.map((series) => (
                        <Line
                          key={series.key}
                          type="monotone"
                          dataKey={series.key}
                          name={series.label}
                          stroke={series.color}
                          strokeWidth={series.key === "total_loss" ? 2.2 : 1.6}
                          dot={false}
                          activeDot={{ r: 4 }}
                          isAnimationActive={false}
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <div className="training-legend">
                  {LOSS_SERIES.map((series) => (
                    <span key={series.key}>
                      <i style={{ backgroundColor: series.color }} />
                      {series.label}
                    </span>
                  ))}
                </div>
                <p className="training-semantics">
                  {artifact.training.step_semantics}
                </p>
              </div>
            </>
          );
        }}
      </ArtifactPanel>
    </section>
  );
}
