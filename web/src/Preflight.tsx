import {
  CheckCircle2,
  TriangleAlert,
  CircleDashed,
  CircleX,
} from "lucide-react";
import type { Check, Stage } from "./generated/result";
import "./preflight.css";

const stages: Stage[] = ["Forward", "Loss", "Gradients", "Optimizer", "Step"];
const icons = {
  pass: CheckCircle2,
  warning: TriangleAlert,
  error: CircleX,
  skipped: CircleDashed,
};
const labels = {
  pass: "Passed",
  warning: "Review",
  error: "Failed",
  skipped: "Skipped",
};

export function Preflight({
  profiled,
  checks,
  locate,
}: {
  checks: Check[];
  profiled?: boolean;
  locate: (path: string) => void;
}) {
  const issues = checks.filter(
    (c) => c.status === "warning" || c.status === "error",
  );
  const groups = stages.map((stage) => {
    const entries = checks.filter((c) => c.stage === stage);
    const status =
      (["error", "warning", "pass", "skipped"] as const).find((s) =>
        entries.some((c) => c.status === s),
      ) ?? "skipped";
    return { stage, status, Icon: icons[status] };
  });
  return (
    <details className="preflight" open={issues.length > 0}>
      <summary>
        <strong>Pre-training checks</strong>
        <span className="pfCount">
          {issues.length ? `${issues.length} to review` : "No issues found"} ·
          {profiled ? "Final batch" : "One batch"}
        </span>
        <span className="pfStages">
          {groups.map(({ stage, status, Icon }) => (
            <span className={status} key={stage} title={labels[status]}>
              <Icon size={15} aria-label={labels[status]} />
              {stage}
            </span>
          ))}
        </span>
      </summary>
      <div className="pfBody">
        {[
          ...issues,
          ...checks.filter(
            (c) => c.status === "pass" || c.status === "skipped",
          ),
        ].map((c, i) => {
          const Icon = icons[c.status];
          return (
            <div className="pfRow" key={i}>
              <b className={c.status}>
                <Icon size={15} />
                {c.stage} · {labels[c.status]}
              </b>
              <span>{c.message}</span>
              {c.module_path != null && (
                <button onClick={() => locate(c.module_path!)}>
                  Locate {c.module_path || "model"}
                </button>
              )}
            </div>
          );
        })}
      </div>
    </details>
  );
}
