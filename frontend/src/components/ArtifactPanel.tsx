import { AlertCircle, FileQuestion, LoaderCircle, RefreshCw } from "lucide-react";
import type { ReactNode } from "react";
import type { ArtifactLoadError } from "../services/artifactService";

export type AsyncValue<T> =
  | { status: "loading" }
  | { status: "ready"; data: T }
  | { status: "error"; error: ArtifactLoadError };

interface ArtifactPanelProps<T> {
  state: AsyncValue<T>;
  artifactName: string;
  onRetry: () => void;
  children: (data: T) => ReactNode;
}

export function ArtifactPanel<T>({
  state,
  artifactName,
  onRetry,
  children,
}: ArtifactPanelProps<T>) {
  if (state.status === "loading") {
    return (
      <div className="artifact-state" role="status">
        <LoaderCircle className="spin" size={22} />
        <span>Loading {artifactName}…</span>
      </div>
    );
  }

  if (state.status === "error") {
    const missing = state.error.kind === "missing";
    return (
      <div className="artifact-state artifact-error" role="alert">
        {missing ? <FileQuestion size={22} /> : <AlertCircle size={22} />}
        <div>
          <strong>{missing ? "Artifact unavailable" : "Could not read artifact"}</strong>
          <p>{state.error.message}</p>
        </div>
        <button className="icon-button retry-button" onClick={onRetry} aria-label={`Retry loading ${artifactName}`}>
          <RefreshCw size={17} />
        </button>
      </div>
    );
  }

  return <>{children(state.data)}</>;
}
