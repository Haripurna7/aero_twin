import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Grid3X3, MapPinned, Target } from "lucide-react";
import { ArtifactPanel, type AsyncValue } from "./ArtifactPanel";
import { MetricCard } from "./MetricCard";
import type {
  ModelName,
  SpatialArtifact,
  SpatialRegion,
} from "../types/artifacts";

interface SpatialSectionProps {
  state: AsyncValue<SpatialArtifact>;
  onRetry: () => void;
}

const MODEL_LABELS: Record<ModelName, string> = {
  baseline: "Baseline · Uniform",
  experiment_C_adaptive: "Experiment C · Adaptive",
};

function formatMetric(value: number): string {
  return value.toFixed(5);
}

function getWorstRegion(regions: SpatialRegion[]): SpatialRegion {
  return regions.reduce((worst, region) =>
    region.mae > worst.mae ? region : worst,
  );
}

export function SpatialSection({ state, onRetry }: SpatialSectionProps) {
  const [selectedModel, setSelectedModel] =
    useState<ModelName>("baseline");
  const [selectedTime, setSelectedTime] = useState<number | null>(null);
  const [selectedZ, setSelectedZ] = useState<number | null>(null);

  return (
    <section className="content-section" id="spatial">
      <div className="section-heading">
        <div>
          <span className="eyebrow">REGIONAL ERROR EVALUATION</span>
          <h2>Spatial error analysis</h2>
          <p>Inspect region-wise errors over the backend’s uniform grid partition.</p>
        </div>
        <span className="source-chip">Static artifact · JSON</span>
      </div>
      <ArtifactPanel
        state={state}
        artifactName="spatial analysis"
        onRetry={onRetry}
      >
        {(artifact) => {
          const model = artifact.models[selectedModel];
          const time = artifact.time_points.includes(selectedTime ?? NaN)
            ? selectedTime!
            : artifact.time_points[0];
          const slice = model.time_slices.find((item) => item.time === time);
          if (!slice) {
            return (
              <div className="artifact-state artifact-error" role="alert">
                Spatial results do not contain the selected time point.
              </div>
            );
          }

          const zIndices = Array.from(
            new Set(slice.regions.map((region) => region.grid_index[2])),
          ).sort((left, right) => left - right);
          const zIndex = zIndices.includes(selectedZ ?? -1)
            ? selectedZ!
            : zIndices[0];
          const planeRegions = slice.regions
            .filter((region) => region.grid_index[2] === zIndex)
            .sort(
              (left, right) =>
                left.grid_index[1] - right.grid_index[1] ||
                left.grid_index[0] - right.grid_index[0],
            );
          const highestRegion = getWorstRegion(slice.regions);
          const maximumMae = Math.max(
            ...slice.regions.map((region) => region.mae),
          );
          const distribution = [...slice.regions]
            .sort((left, right) => right.mae - left.mae)
            .map((region) => ({
              region: region.region_id,
              mae: region.mae,
            }));

          return (
            <>
              <div className="spatial-controls panel">
                <label>
                  <span>Model</span>
                  <select
                    value={selectedModel}
                    onChange={(event) =>
                      setSelectedModel(event.target.value as ModelName)
                    }
                  >
                    {(Object.keys(MODEL_LABELS) as ModelName[]).map((name) => (
                      <option key={name} value={name}>{MODEL_LABELS[name]}</option>
                    ))}
                  </select>
                </label>
                <label>
                  <span>Normalized time (τ)</span>
                  <select
                    value={time}
                    onChange={(event) =>
                      setSelectedTime(Number(event.target.value))
                    }
                  >
                    {artifact.time_points.map((point) => (
                      <option key={point} value={point}>{point.toFixed(1)}</option>
                    ))}
                  </select>
                </label>
                <label>
                  <span>Grid plane · z index</span>
                  <select
                    value={zIndex}
                    onChange={(event) => setSelectedZ(Number(event.target.value))}
                  >
                    {zIndices.map((index) => (
                      <option key={index} value={index}>{index}</option>
                    ))}
                  </select>
                </label>
                <span className="source-chip">{artifact.regions_per_axis} × {artifact.regions_per_axis} × {artifact.regions_per_axis} grid</span>
              </div>

              <div className="metric-grid three">
                <MetricCard
                  label="Regions at selected time"
                  value={String(slice.regions.length)}
                  detail={`${artifact.samples_per_region} samples per region`}
                  icon={<Grid3X3 size={18} />}
                  tone="blue"
                />
                <MetricCard
                  label="Highest regional MAE"
                  value={formatMetric(highestRegion.mae)}
                  detail={`${highestRegion.region_id} · index [${highestRegion.grid_index.join(", ")}]`}
                  icon={<Target size={18} />}
                  tone="amber"
                />
                <MetricCard
                  label="Selected evaluation"
                  value={time.toFixed(1)}
                  detail={`${MODEL_LABELS[selectedModel]} · normalized τ`}
                  icon={<MapPinned size={18} />}
                  tone="teal"
                />
              </div>

              <div className="spatial-visual-grid">
                <div className="panel heatmap-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Regional MAE heatmap</h3>
                      <p>Grid indices x/y at the selected z-index plane.</p>
                    </div>
                    <span className="heatmap-scale-label">Lower <i /> Higher</span>
                  </div>
                  <div
                    className="region-heatmap"
                    role="img"
                    aria-label={`MAE heatmap for ${MODEL_LABELS[selectedModel]} at time ${time}, z index ${zIndex}`}
                    style={{
                      gridTemplateColumns: `repeat(${artifact.regions_per_axis}, minmax(0, 1fr))`,
                    }}
                  >
                    {planeRegions.map((region) => {
                      const intensity =
                        maximumMae > 0 ? region.mae / maximumMae : 0;
                      return (
                        <div
                          className="region-tile"
                          key={region.region_id}
                          style={{
                            gridColumn: region.grid_index[0] + 1,
                            gridRow: artifact.regions_per_axis - region.grid_index[1],
                            backgroundColor: `hsl(212 78% ${94 - intensity * 34}%)`,
                          }}
                          title={`${region.region_id} · MAE ${formatMetric(region.mae)}`}
                        >
                          <span>{region.region_id}</span>
                          <strong>{formatMetric(region.mae)}</strong>
                        </div>
                      );
                    })}
                  </div>
                  <div className="grid-axis-caption">
                    <span>y index ↑</span>
                    <span>x index →</span>
                  </div>
                  <p className="chart-note">
                    Cells are backend grid indices, not geographic locations or sensor coordinates.
                  </p>
                </div>

                <div className="panel chart-panel spatial-bars-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>MAE distribution by region</h3>
                      <p>All {slice.regions.length} regions · sorted highest to lowest.</p>
                    </div>
                  </div>
                  <div className="chart-wrap spatial-chart">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={distribution} margin={{ top: 8, right: 12, left: 0, bottom: 52 }}>
                        <CartesianGrid stroke="#e9eef5" vertical={false} />
                        <XAxis
                          dataKey="region"
                          interval={1}
                          angle={-55}
                          textAnchor="end"
                          height={66}
                          tickLine={false}
                          axisLine={false}
                          tick={{ fill: "#718096", fontSize: 8 }}
                        />
                        <YAxis tickLine={false} axisLine={false} tick={{ fill: "#718096", fontSize: 9 }} />
                        <Tooltip formatter={(value) => Number(value).toFixed(5)} />
                        <Bar dataKey="mae" name="MAE" fill="#3977d4" radius={[3, 3, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="worst-region-row">
                    <span className="worst-region-icon"><Target size={15} /></span>
                    <span><small>Highest error region at τ = {time.toFixed(1)}</small><strong>{highestRegion.region_id} · MAE {formatMetric(highestRegion.mae)}</strong></span>
                    <span className="worst-region-index">[{highestRegion.grid_index.join(", ")}]</span>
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
