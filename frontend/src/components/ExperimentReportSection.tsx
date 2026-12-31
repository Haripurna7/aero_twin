import { AlertTriangle, Award, FileText } from "lucide-react";
import { ArtifactPanel, type AsyncValue } from "./ArtifactPanel";
import type { ExperimentReportArtifact } from "../types/artifacts";

interface ExperimentReportSectionProps {
  state: AsyncValue<ExperimentReportArtifact>;
  onRetry: () => void;
}

function formatMetric(value: number): string {
  return value.toExponential(4);
}

export function ExperimentReportSection({
  state,
  onRetry,
}: ExperimentReportSectionProps) {
  return (
    <section className="content-section" id="experiment-report">
      <div className="section-heading">
        <div>
          <span className="eyebrow">RECORDED EXPERIMENT FINDINGS</span>
          <h2>Experiment report</h2>
          <p>Findings, comparisons, and limitations copied from the validated report artifact.</p>
        </div>
        <span className="source-chip">Static artifact · JSON</span>
      </div>
      <ArtifactPanel
        state={state}
        artifactName="experiment report"
        onRetry={onRetry}
      >
        {(artifact) => (
          <>
            <div className="report-best panel">
              <span className="report-best-icon"><Award size={18} /></span>
              <div>
                <span className="dataset-detail-kicker">REPORTED BEST CONFIGURATION</span>
                <h3>{artifact.best_performing_configuration.model}</h3>
                <p>
                  Lowest measured independent MAE:{" "}
                  <strong>
                    {formatMetric(
                      artifact.best_performing_configuration.measured_mae,
                    )}
                  </strong>
                  . Selection rule:{" "}
                  {artifact.best_performing_configuration.selection_rule}.
                </p>
              </div>
            </div>

            <div className="report-grid">
              <section className="panel table-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Model comparison</h3>
                    <p>
                      {artifact.model_comparison.evaluation_samples.toLocaleString()} shared test samples · seed{" "}
                      {artifact.model_comparison.evaluation_seed}
                    </p>
                  </div>
                </div>
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>MODEL</th>
                        <th>MAE</th>
                        <th>RMSE</th>
                        <th>VALIDATION LOSS</th>
                      </tr>
                    </thead>
                    <tbody>
                      {artifact.model_comparison.models.map((model) => (
                        <tr key={model.model}>
                          <td>{model.model}</td>
                          <td>{formatMetric(model.independent_prediction_metrics.mae)}</td>
                          <td>{formatMetric(model.independent_prediction_metrics.rmse)}</td>
                          <td>{formatMetric(model.final_validation_loss)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="panel-footnote">
                  Values are copied from independent prediction metrics and training summaries.
                </p>
              </section>

              <section className="panel report-findings">
                <div className="panel-heading">
                  <div>
                    <h3>Findings</h3>
                    <p>Verbatim conclusions recorded by the report generator.</p>
                  </div>
                </div>
                <ul>
                  {artifact.findings.map((finding, index) => (
                    <li key={`${index}-${finding}`}>{finding}</li>
                  ))}
                </ul>
              </section>
            </div>

            <section className="panel report-limitations">
              <div className="panel-heading">
                <div>
                  <h3><AlertTriangle size={15} /> Documented limitations</h3>
                  <p>Limitations included in the generated report.</p>
                </div>
              </div>
              <ul>
                {artifact.limitations.map((limitation, index) => (
                  <li key={`${index}-${limitation}`}>{limitation}</li>
                ))}
              </ul>
            </section>

            <div className="report-sources">
              <FileText size={14} />
              <span>
                Source JSON: {Object.values(artifact.source_files).join(" · ")}
              </span>
            </div>
          </>
        )}
      </ArtifactPanel>
    </section>
  );
}
