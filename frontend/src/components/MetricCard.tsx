import type { ReactNode } from "react";

interface MetricCardProps {
  label: string;
  value: string;
  detail?: string;
  icon: ReactNode;
  tone?: "blue" | "violet" | "teal" | "amber";
}

export function MetricCard({
  label,
  value,
  detail,
  icon,
  tone = "blue",
}: MetricCardProps) {
  return (
    <article className={`metric-card tone-${tone}`}>
      <div className="metric-card-top">
        <span className="metric-card-label">{label}</span>
        <span className="metric-card-icon">{icon}</span>
      </div>
      <strong className="metric-card-value">{value}</strong>
      {detail && <span className="metric-card-detail">{detail}</span>}
    </article>
  );
}
