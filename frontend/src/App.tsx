import { lazy, Suspense, useEffect, useState } from "react";
import {
  Activity,
  ArrowUpRight,
  BarChart3,
  CheckCircle2,
  ChevronRight,
  CircleHelp,
  Database,
  FileJson2,
  Gauge,
  Grid3X3,
  RefreshCw,
  ShieldCheck,
  Clock3,
  FileText,
  SlidersHorizontal,
} from "lucide-react";
import { ArtifactPanel, type AsyncValue } from "./components/ArtifactPanel";
import { MetricCard } from "./components/MetricCard";
import {
  ArtifactLoadError,
  loadModelComparison,
  loadRobustness,
  loadSpatialAnalysis,
  loadTemporalAnalysis,
  loadDatasetMetadata,
  loadExperimentReport,
  loadPredictionErrorDistribution,
  loadTrainingHistory,
  loadInverseAnalysis,
} from "./services/artifactService";
import type {
  DatasetMetadataArtifact,
  ExperimentReportArtifact,
  ModelComparisonArtifact,
  PredictionErrorDistributionArtifact,
  RobustnessArtifact,
  SpatialArtifact,
  TemporalArtifact,
  TrainingHistoryArtifact,
  InverseAnalysisArtifact,
} from "./types/artifacts";

type SectionId =
  | "overview"
  | "thermal-twin"
  | "inverse-analysis"
  | "comparison"
  | "robustness"
  | "temporal"
  | "spatial"
  | "dataset"
  | "training"
  | "prediction-errors"
  | "experiment-report";

const ComparisonSection = lazy(() =>
  import("./components/ComparisonSection").then((module) => ({
    default: module.ComparisonSection,
  })),
);
const ThermalTwinSection = lazy(() =>
  import("./components/ThermalTwinSection").then((module) => ({
    default: module.ThermalTwinSection,
  })),
);
const InverseAnalysisSection = lazy(() =>
  import("./components/InverseAnalysisSection").then((module) => ({
    default: module.InverseAnalysisSection,
  })),
);
const RobustnessSection = lazy(() =>
  import("./components/RobustnessSection").then((module) => ({
    default: module.RobustnessSection,
  })),
);
const TemporalSection = lazy(() =>
  import("./components/TemporalSection").then((module) => ({
    default: module.TemporalSection,
  })),
);
const SpatialSection = lazy(() =>
  import("./components/SpatialSection").then((module) => ({
    default: module.SpatialSection,
  })),
);
const DatasetSection = lazy(() =>
  import("./components/DatasetSection").then((module) => ({
    default: module.DatasetSection,
  })),
);
const TrainingSection = lazy(() =>
  import("./components/TrainingSection").then((module) => ({
    default: module.TrainingSection,
  })),
);
const PredictionErrorSection = lazy(() =>
  import("./components/PredictionErrorSection").then((module) => ({
    default: module.PredictionErrorSection,
  })),
);
const ExperimentReportSection = lazy(() =>
  import("./components/ExperimentReportSection").then((module) => ({
    default: module.ExperimentReportSection,
  })),
);

function useArtifactData() {
  const [refreshKey, setRefreshKey] = useState(0);
  const [comparison, setComparison] = useState<
    AsyncValue<ModelComparisonArtifact>
  >({ status: "loading" });
  const [robustness, setRobustness] = useState<
    AsyncValue<RobustnessArtifact>
  >({ status: "loading" });
  const [temporal, setTemporal] = useState<AsyncValue<TemporalArtifact>>({
    status: "loading",
  });
  const [spatial, setSpatial] = useState<AsyncValue<SpatialArtifact>>({
    status: "loading",
  });
  const [dataset, setDataset] = useState<
    AsyncValue<DatasetMetadataArtifact>
  >({ status: "loading" });
  const [training, setTraining] = useState<
    AsyncValue<TrainingHistoryArtifact>
  >({ status: "loading" });
  const [predictionErrors, setPredictionErrors] = useState<
    AsyncValue<PredictionErrorDistributionArtifact>
  >({ status: "loading" });
  const [experimentReport, setExperimentReport] = useState<
    AsyncValue<ExperimentReportArtifact>
  >({ status: "loading" });
  const [inverse, setInverse] = useState<
    AsyncValue<InverseAnalysisArtifact>
  >({ status: "loading" });

  useEffect(() => {
    let active = true;
    setComparison({ status: "loading" });
    setRobustness({ status: "loading" });
    setTemporal({ status: "loading" });
    setSpatial({ status: "loading" });
    setDataset({ status: "loading" });
    setTraining({ status: "loading" });
    setPredictionErrors({ status: "loading" });
    setExperimentReport({ status: "loading" });
    setInverse({ status: "loading" });

    const load = <T,>(
      loader: () => Promise<T>,
      setState: (state: AsyncValue<T>) => void,
      unavailableMessage: string,
    ) => {
      void loader()
        .then((data) => {
          if (active) setState({ status: "ready", data });
        })
        .catch((error: unknown) => {
          if (!active) return;
          const artifactError =
            error instanceof ArtifactLoadError
              ? error
              : new ArtifactLoadError("network", unavailableMessage);
          setState({ status: "error", error: artifactError });
        });
    };

    load(loadModelComparison, setComparison, "Unable to load model comparison.");
    load(loadRobustness, setRobustness, "Unable to load robustness summary.");
    load(loadTemporalAnalysis, setTemporal, "Unable to load temporal analysis.");
    load(loadSpatialAnalysis, setSpatial, "Unable to load spatial analysis.");
    load(loadDatasetMetadata, setDataset, "Unable to load dataset metadata.");
    load(loadTrainingHistory, setTraining, "Unable to load training history.");
    load(
      loadPredictionErrorDistribution,
      setPredictionErrors,
      "Unable to load prediction error distribution.",
    );
    load(
      loadExperimentReport,
      setExperimentReport,
      "Unable to load experiment report.",
    );
    load(
      loadInverseAnalysis,
      setInverse,
      "Unable to load inverse thermal analysis.",
    );

    return () => {
      active = false;
    };
  }, [refreshKey]);

  return {
    comparison,
    robustness,
    temporal,
    spatial,
    dataset,
    training,
    predictionErrors,
    experimentReport,
    inverse,
    reload: () => setRefreshKey((key) => key + 1),
  };
}

function OverviewSection({
  comparison,
  robustness,
  temporal,
  spatial,
  dataset,
  training,
  predictionErrors,
  experimentReport,
  inverse,
  onRetry,
}: {
  comparison: AsyncValue<ModelComparisonArtifact>;
  robustness: AsyncValue<RobustnessArtifact>;
  temporal: AsyncValue<TemporalArtifact>;
  spatial: AsyncValue<SpatialArtifact>;
  dataset: AsyncValue<DatasetMetadataArtifact>;
  training: AsyncValue<TrainingHistoryArtifact>;
  predictionErrors: AsyncValue<PredictionErrorDistributionArtifact>;
  experimentReport: AsyncValue<ExperimentReportArtifact>;
  inverse: AsyncValue<InverseAnalysisArtifact>;
  onRetry: () => void;
}) {
  const comparisonData =
    comparison.status === "ready" ? comparison.data : undefined;
  const robustnessData =
    robustness.status === "ready" ? robustness.data : undefined;
  const artifactCount = [
    comparison,
    robustness,
    temporal,
    spatial,
    dataset,
    training,
    predictionErrors,
    experimentReport,
    inverse,
  ].filter((artifact) => artifact.status === "ready").length;

  return (
    <section className="content-section overview-section" id="overview">
      <div className="section-heading">
        <div>
          <span className="eyebrow">PROJECT OVERVIEW</span>
          <h2>Thermal PINN evaluation</h2>
          <p>Inspect measured model performance and multi-seed robustness results.</p>
        </div>
        <span className="availability-chip">
          <span className="availability-dot" />
          {artifactCount}/9 artifacts available
        </span>
      </div>

      <div className="overview-banner">
        <div className="overview-banner-icon"><Activity size={21} /></div>
        <div className="overview-banner-copy">
          <span>3D TRANSIENT HEAT CONDUCTION</span>
          <h3>Physics-informed model evaluation</h3>
          <p>Analytical reference · normalized spatial and time coordinates · static experiment outputs</p>
        </div>
        <div className="overview-banner-tag"><ShieldCheck size={15} /> Evaluation workspace</div>
      </div>

      <div className="metric-grid four">
        <MetricCard
          label="Compared configurations"
          value={comparisonData ? String(comparisonData.models.length) : "Unavailable"}
          detail={comparisonData ? "Baseline and Experiments A–C" : "Comparison artifact not loaded"}
          icon={<BarChart3 size={18} />}
          tone="blue"
        />
        <MetricCard
          label="Comparison test samples"
          value={comparisonData ? comparisonData.evaluation_samples.toLocaleString() : "Unavailable"}
          detail={comparisonData ? `Seed ${comparisonData.evaluation_seed}` : "No comparison metadata"}
          icon={<Database size={18} />}
          tone="violet"
        />
        <MetricCard
          label="Robustness seeds"
          value={robustnessData ? String(robustnessData.training_seeds.length) : "Unavailable"}
          detail={robustnessData ? robustnessData.training_seeds.join(" · ") : "Robustness artifact not loaded"}
          icon={<Gauge size={18} />}
          tone="teal"
        />
        <MetricCard
          label="Robustness test samples"
          value={robustnessData ? robustnessData.evaluation.samples.toLocaleString() : "Unavailable"}
          detail={robustnessData ? `Seed ${robustnessData.evaluation.seed}` : "No robustness metadata"}
          icon={<FileJson2 size={18} />}
          tone="amber"
        />
      </div>

      <div className="overview-bottom">
        <div className="panel overview-source">
          <div className="panel-heading">
            <div>
              <h3>Artifact status</h3>
              <p>Loaded from local static JSON files. No API or live feed is used.</p>
            </div>
          </div>
          <div className="source-list">
            <ArtifactPanel
              state={comparison}
              artifactName="model comparison"
              onRetry={onRetry}
            >
              {() => (
                <div className="source-row">
                  <span className="source-file-icon"><FileJson2 size={16} /></span>
                  <span><strong>Model comparison</strong><small>results/evaluations/model_comparison.json</small></span>
                  <span className="source-ready"><CheckCircle2 size={16} /> Loaded</span>
                </div>
              )}
            </ArtifactPanel>
            <ArtifactPanel
              state={robustness}
              artifactName="robustness summary"
              onRetry={onRetry}
            >
              {() => (
                <div className="source-row">
                  <span className="source-file-icon"><FileJson2 size={16} /></span>
                  <span><strong>Robustness summary</strong><small>results/robustness_evaluation/robustness_summary.json</small></span>
                  <span className="source-ready"><CheckCircle2 size={16} /> Loaded</span>
                </div>
              )}
            </ArtifactPanel>
            <ArtifactPanel
              state={temporal}
              artifactName="temporal analysis"
              onRetry={onRetry}
            >
              {() => (
                <div className="source-row">
                  <span className="source-file-icon"><FileJson2 size={16} /></span>
                  <span><strong>Temporal analysis</strong><small>results/evaluations/time_error_analysis.json</small></span>
                  <span className="source-ready"><CheckCircle2 size={16} /> Loaded</span>
                </div>
              )}
            </ArtifactPanel>
            <ArtifactPanel
              state={spatial}
              artifactName="spatial analysis"
              onRetry={onRetry}
            >
              {() => (
                <div className="source-row">
                  <span className="source-file-icon"><FileJson2 size={16} /></span>
                  <span><strong>Spatial analysis</strong><small>results/evaluations/spatial_error_analysis.json</small></span>
                  <span className="source-ready"><CheckCircle2 size={16} /> Loaded</span>
                </div>
              )}
            </ArtifactPanel>
            <ArtifactPanel
              state={dataset}
              artifactName="dataset metadata"
              onRetry={onRetry}
            >
              {() => (
                <div className="source-row">
                  <span className="source-file-icon"><FileJson2 size={16} /></span>
                  <span><strong>Dataset metadata</strong><small>results/dashboard/dataset_metadata.json</small></span>
                  <span className="source-ready"><CheckCircle2 size={16} /> Loaded</span>
                </div>
              )}
            </ArtifactPanel>
            <ArtifactPanel
              state={training}
              artifactName="baseline training history"
              onRetry={onRetry}
            >
              {() => (
                <div className="source-row">
                  <span className="source-file-icon"><FileJson2 size={16} /></span>
                  <span><strong>Baseline training history</strong><small>results/dashboard/training_history.json</small></span>
                  <span className="source-ready"><CheckCircle2 size={16} /> Loaded</span>
                </div>
              )}
            </ArtifactPanel>
            <ArtifactPanel
              state={predictionErrors}
              artifactName="prediction error distribution"
              onRetry={onRetry}
            >
              {() => (
                <div className="source-row">
                  <span className="source-file-icon"><FileJson2 size={16} /></span>
                  <span><strong>Prediction error distribution</strong><small>results/dashboard/experiment_analysis/prediction_error_distribution.json</small></span>
                  <span className="source-ready"><CheckCircle2 size={16} /> Loaded</span>
                </div>
              )}
            </ArtifactPanel>
            <ArtifactPanel
              state={experimentReport}
              artifactName="experiment report"
              onRetry={onRetry}
            >
              {() => (
                <div className="source-row">
                  <span className="source-file-icon"><FileText size={16} /></span>
                  <span><strong>Experiment report</strong><small>results/dashboard/experiment_analysis/experiment_report.json</small></span>
                  <span className="source-ready"><CheckCircle2 size={16} /> Loaded</span>
                </div>
              )}
            </ArtifactPanel>
            <ArtifactPanel
              state={inverse}
              artifactName="inverse thermal analysis"
              onRetry={onRetry}
            >
              {() => (
                <div className="source-row">
                  <span className="source-file-icon"><SlidersHorizontal size={16} /></span>
                  <span><strong>Inverse thermal analysis</strong><small>results/evaluations/baseline/inverse_analysis.json</small></span>
                  <span className="source-ready"><CheckCircle2 size={16} /> Loaded</span>
                </div>
              )}
            </ArtifactPanel>
          </div>
        </div>
        <aside className="panel overview-note">
          <CircleHelp size={20} />
          <h3>Reading these results</h3>
          <p>Comparison metrics use a shared independent analytical test set. Robustness metrics compare separately seeded training runs evaluated on the same independent sample.</p>
          <a href="#comparison">Explore model comparison <ArrowUpRight size={14} /></a>
        </aside>
      </div>
    </section>
  );
}

const NAV_ITEMS: { id: SectionId; label: string; icon: typeof Activity }[] = [
  { id: "overview", label: "Overview", icon: Gauge },
  { id: "thermal-twin", label: "3D thermal twin", icon: Grid3X3 },
  { id: "inverse-analysis", label: "Inverse analysis", icon: SlidersHorizontal },
  { id: "comparison", label: "Model comparison", icon: BarChart3 },
  { id: "robustness", label: "Robustness analysis", icon: ShieldCheck },
  { id: "temporal", label: "Temporal analysis", icon: Clock3 },
  { id: "spatial", label: "Spatial analysis", icon: Grid3X3 },
  { id: "dataset", label: "Dataset summary", icon: Database },
  { id: "training", label: "Training & evaluation", icon: Gauge },
  { id: "prediction-errors", label: "Prediction errors", icon: BarChart3 },
  { id: "experiment-report", label: "Experiment report", icon: FileText },
];

export default function App() {
  const {
    comparison,
    robustness,
    temporal,
    spatial,
    dataset,
    training,
    predictionErrors,
    experimentReport,
    inverse,
    reload,
  } = useArtifactData();
  const [activeSection, setActiveSection] = useState<SectionId>("overview");

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#overview" onClick={() => setActiveSection("overview")}>
          <span className="brand-mark"><Activity size={20} strokeWidth={2.5} /></span>
          <span className="brand-copy"><strong>AeroTwin</strong><small>THERMAL SYSTEMS</small></span>
        </a>
        <div className="sidebar-label">WORKSPACE</div>
        <nav className="side-nav" aria-label="Dashboard sections">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
            <a
              href={`#${id}`}
              className={`nav-item ${activeSection === id ? "active" : ""}`}
              key={id}
              onClick={() => setActiveSection(id)}
            >
              <Icon size={18} />
              <span>{label}</span>
              {activeSection === id && <ChevronRight className="nav-chevron" size={15} />}
            </a>
          ))}
        </nav>
        <div className="sidebar-spacer" />
        <div className="sidebar-project-card">
          <div className="project-card-icon"><Activity size={15} /></div>
          <span className="sidebar-project-kicker">CURRENT PROJECT</span>
          <strong>3D Heat Conduction</strong>
          <span className="project-card-status"><i /> Static evaluation artifacts</span>
        </div>
        <div className="sidebar-footer">AEROTWIN <span>·</span> PINN EVALUATION</div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb"><span>Workspace</span><ChevronRight size={14} /><strong>Evaluation dashboard</strong></div>
          <div className="topbar-actions">
            <span className="static-mode-badge"><span /> Static artifact mode</span>
            <button className="refresh-button" onClick={reload}>
              <RefreshCw size={15} /> Refresh data
            </button>
            <span className="avatar">AT</span>
          </div>
        </header>

        <div className="page-content">
          <div className="page-title-row">
            <div>
              <div className="eyebrow page-eyebrow">AEROTWIN / MODEL VALIDATION</div>
              <h1>Evaluation dashboard</h1>
              <p>Performance and repeatability of physics-informed thermal models.</p>
            </div>
            <div className="run-status"><span className="status-pulse" /> Artifact-backed view</div>
          </div>

          <OverviewSection
            comparison={comparison}
            robustness={robustness}
            temporal={temporal}
            spatial={spatial}
            dataset={dataset}
            training={training}
            predictionErrors={predictionErrors}
            experimentReport={experimentReport}
            inverse={inverse}
            onRetry={reload}
          />
          <Suspense fallback={<div className="artifact-state">Preparing 3D thermal twin…</div>}>
            <ThermalTwinSection />
          </Suspense>
          <Suspense fallback={<div className="artifact-state">Preparing inverse analysis…</div>}>
            <InverseAnalysisSection state={inverse} onRetry={reload} />
          </Suspense>
          <Suspense fallback={<div className="artifact-state">Preparing chart view…</div>}>
            <ComparisonSection state={comparison} onRetry={reload} />
          </Suspense>
          <Suspense fallback={<div className="artifact-state">Preparing chart view…</div>}>
            <RobustnessSection state={robustness} onRetry={reload} />
          </Suspense>
          <Suspense fallback={<div className="artifact-state">Preparing chart view…</div>}>
            <TemporalSection state={temporal} onRetry={reload} />
          </Suspense>
          <Suspense fallback={<div className="artifact-state">Preparing chart view…</div>}>
            <SpatialSection state={spatial} onRetry={reload} />
          </Suspense>
          <Suspense fallback={<div className="artifact-state">Preparing dataset view…</div>}>
            <DatasetSection state={dataset} onRetry={reload} />
          </Suspense>
          <Suspense fallback={<div className="artifact-state">Preparing chart view…</div>}>
            <TrainingSection state={training} onRetry={reload} />
          </Suspense>
          <Suspense fallback={<div className="artifact-state">Preparing chart view…</div>}>
            <PredictionErrorSection state={predictionErrors} onRetry={reload} />
          </Suspense>
          <Suspense fallback={<div className="artifact-state">Preparing report view…</div>}>
            <ExperimentReportSection state={experimentReport} onRetry={reload} />
          </Suspense>
          <footer className="page-footer">
            <span>AeroTwin · Backend evaluation artifacts</span>
            <span>Values shown are loaded from recorded experiment JSON.</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
