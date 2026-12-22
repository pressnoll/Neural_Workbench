import type { Row, State, Action } from "../state/store";
import { groupKey, match } from "../state/store";
import type { TensorInfo } from "../generated/result";
import {
  ChevronRight,
  ChevronDown,
  Box,
  Layers3,
  ArrowRight,
} from "lucide-react";
export const count = (n: number) => n.toLocaleString("en-US");
export const shape = (v: TensorInfo[]) =>
  v.map((t) => t.shape.join(" × ") || "scalar").join(" · ") || "—";
export function Card({
  row,
  state,
  send,
}: {
  row: Row;
  state: State;
  send: (a: Action) => void;
}) {
  const { node: n, depth, group, tag, key, parent } = row,
    expanded = state.open.has(key),
    branch = !!(group || n.children.length);
  const pct = parent.param_count
    ? (100 * n.param_count) / parent.param_count
    : 0;
  const findings = state.result.checks?.filter((c) => c.module_path === n.id);
  const failed =
    state.result.error?.module_path === n.id ||
    findings?.some((c) => c.status === "error");
  const warning = findings?.some((c) => c.status === "warning");
  const label = n.id.split(".").pop();
  const Chevron = expanded ? ChevronDown : ChevronRight;
  const Icon = branch ? Layers3 : Box;
  const toggle = () => send({ type: "toggle", id: key });
  return (
    <div
      data-path={n.id}
      role="treeitem"
      aria-level={depth + 1}
      aria-selected={state.selected === n.id}
      aria-expanded={branch ? expanded : undefined}
      aria-label={n.id + " " + n.class}
      className={[
        "card",
        failed ? "failed" : warning ? "pfWarning" : "",
        match(n, state.query) ? "match" : "",
      ].join(" ")}
      style={{ paddingLeft: Math.min(depth, 5) * 14 + 8 }}
      onClick={() => send({ type: "select", id: n.id })}
    >
      <div className="identity">
        {branch ? (
          <button
            className="twist"
            aria-label={
              (expanded ? "Collapse " : "Expand ") +
              (group ? "group " : "") +
              n.id
            }
            onClick={(e) => {
              e.stopPropagation();
              toggle();
            }}
          >
            <Chevron />
          </button>
        ) : (
          <span className="twist" />
        )}
        <Icon className="moduleIcon" />
        <div className="names">
          <strong title={n.id}>{label}</strong>
          <small title={n.class}>{n.class}</small>
        </div>
        {tag && (
          <button
            className="badge"
            aria-label={
              (group ? "Show " : "Fold ") +
              tag.count +
              " repeats of " +
              tag.first
            }
            onClick={(e) => {
              e.stopPropagation();
              send({ type: "toggle", id: groupKey(tag) });
            }}
          >
            {group ? "× " + tag.count : "Fold × " + tag.count}
          </button>
        )}
      </div>
      <div className="io">
        <span title={shape(n.in_shapes)}>{shape(n.in_shapes)}</span>
        <ArrowRight />
        <span title={shape(n.out_shapes)}>{shape(n.out_shapes)}</span>
      </div>
      <div className="amount" title={pct.toFixed(2) + "% of parent"}>
        {count(n.param_count)}
        <div className="bar">
          <div style={{ width: Math.min(100, pct) + "%" }} />
        </div>
      </div>
    </div>
  );
}
