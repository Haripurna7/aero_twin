import { Activity, Database, Grid2X2, Thermometer } from "lucide-react";
import { ArtifactPanel, type AsyncValue } from "./ArtifactPanel";
import { MetricCard } from "./MetricCard";
import type { DatasetMetadataArtifact } from "../types/artifacts";

interface DatasetSectionProps {
  state: AsyncValue<DatasetMetadataArtifact>;
  onRetry: () => void;
}

export function DatasetSection({ state, onRetry }: DatasetSectionProps) {
  return (
    <section className="content-section" id="dataset">
      <div className="section-heading">
        <div>
          <span className="eyebrow">DATASET DETAILS</span>
          <h2>Dataset summary</h2>
          <p>Observed tensor dimensions and verified generation metadata.</p>
        </div>
        <span className="source-chip">Static artifact · JSON</span>
      </div>
      <ArtifactPanel
        state={state}
        artifactName="dataset metadata"
        onRetry={onRetry}
      >
        {(artifact) => (
          <>
            <div className="metric-grid four">
              <MetricCard
                label="Total samples"
                value={artifact.sample_count.toLocaleString()}
                detail={artifact.source_file}
                icon={<Database size={18} />}
                tone="blue"
              />
              <MetricCard
                label="Training samples"
                value={artifact.training_samples.toLocaleString()}
                detail="Baseline training split"
                icon={<Activity size={18} />}
                tone="violet"
              />
              <MetricCard
                label="Validation samples"
                value={artifact.validation_samples.toLocaleString()}
                detail="Held-out baseline split"
                icon={<Grid2X2 size={18} />}
                tone="teal"
              />
              <MetricCard
                label="Input dimensions"
                value={`${artifact.inputs.dimension} → ${artifact.target.dimension}`}
                detail="Features to target"
                icon={<Thermometer size={18} />}
                tone="amber"
              />
            </div>

            <div className="dataset-details-grid">
              <article className="panel dataset-detail-card">
                <div className="dataset-detail-icon input"><Grid2X2 size={17} /></div>
                <div>
                  <span className="dataset-detail-kicker">MODEL INPUT</span>
                  <h3>Normalized space-time coordinates</h3>
                  <p>
                    Four floating-point values per sample:{" "}
                    <strong>{artifact.inputs.variable_names.join(", ")}</strong>.
                    The observed tensor shape is{" "}
                    <strong>{artifact.inputs.shape.join(" × ")}</strong>{" "}
                    ({artifact.inputs.dtype}); coordinates are defined on{" "}
                    [{artifact.inputs.coordinate_domain.join(", ")}].
                  </p>
                </div>
              </article>
              <article className="panel dataset-detail-card">
                <div className="dataset-detail-icon target"><Thermometer size={17} /></div>
                <div>
                  <span className="dataset-detail-kicker">MODEL OUTPUT</span>
                  <h3>{artifact.target.name} · normalized temperature</h3>
                  <p>
                    {artifact.target.description} The observed target shape is{" "}
                    <strong>{artifact.target.shape.join(" × ")}</strong>{" "}
                    ({artifact.target.dtype}).
                  </p>
                </div>
              </article>
            </div>

            <div className="dataset-provenance panel">
              <span>
                Training seed {artifact.training_random_seed}; dataset seed{" "}
                {artifact.generation.settings_verified
                  ? artifact.generation.random_seed
                  : "not verified"}
                .
              </span>
              <span>
                {artifact.generation.settings_verified
                  ? `Verified generator diffusion: ${artifact.generation.diffusion}.`
                  : "Dataset generation settings were not recorded or could not be verified."}
              </span>
            </div>
          </>
        )}
      </ArtifactPanel>
    </section>
  );
}
