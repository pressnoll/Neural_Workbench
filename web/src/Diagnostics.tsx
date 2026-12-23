import { useRef, useState, useMemo, useEffect } from "react";
import {
  TriangleAlert,
  ChevronRight,
  CheckCircle2,
  CircleDashed,
} from "lucide-react";
import { editorLink } from "./live";
import { all } from "./state/store";
import type { Result, LoaderError, TensorInfo } from "./generated/result";
import { diagnose, inputMismatch } from "./diagnose";
import "./diagnostics.css";
type Run = {
  result: Result;
  error: LoaderError;
  revision?: number;
  editor?: string;
};
function source(e: LoaderError) {
  return (
    (e.file?.split(/[\\/]/).pop() || "") + (e.line ? " · line " + e.line : "")
  );
}
function tensors(list: TensorInfo[]) {
  return (
    list.map((t) => "[" + t.shape.join(", ") + "] " + t.dtype).join(" · ") ||
    "Not recorded"
  );
}
export function Diagnostics({
  result,
  editor,
  revision,
  retained,
  toggle,
  locate,
}: {
  result?: Result | null;
  editor?: string;
  revision?: number;
  retained: boolean;
  toggle?: () => void;
  locate?: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [run, pin] = useState<Run>();
  const e = result?.error,
    d = e && diagnose(e);
  const changed = run && revision !== run.revision;
  return (
    <>
      {e && result && d && (
        <div className="dxBar">
          <TriangleAlert aria-hidden />
          <div role="status">
            <strong>Diagnostics · {d.title}</strong>{" "}
            {e.module_path ?? source(e)} · {d.summary}
          </div>
          <small>
            {retained
              ? "Last successful model"
              : result.root
                ? "Partial result"
                : "No model loaded"}
          </small>
          {toggle && (
            <button onClick={toggle}>
              {retained ? "Inspect partial result" : "Last good model"}
            </button>
          )}
          {locate && <button onClick={locate}>Locate</button>}
          <button
            className="dxAction"
            onClick={() => {
              pin({ result, error: e, revision, editor });
              dialog.current?.showModal();
            }}
          >
            See details <ChevronRight />
          </button>
        </div>
      )}
      <dialog
        className="dx"
        aria-label="Error inspector"
        ref={dialog}
        onClose={() => pin(undefined)}
      >
        {run && (
          <>
            <div className="dxTop">
              <strong>
                Error inspector{" "}
                {run.revision != null && " · Run " + run.revision}
              </strong>
              {changed && (
                <small role="status">
                  Run changed · viewing saved diagnosis
                </small>
              )}
              <button onClick={() => dialog.current?.close()}>
                Back to workspace
              </button>
            </div>
            <Report run={run} />
          </>
        )}
      </dialog>
    </>
  );
}
function Report({ run }: { run: Run }) {
  const { error: e, result, editor } = run,
    d = diagnose(e);
  const calls = useMemo(
    () =>
      result.root
        ? all(result.root)
            .flatMap((n) => n.calls.map((c) => ({ n, c })))
            .sort((a, b) => a.c.exec_index - b.c.exec_index)
        : [],
    [result],
  );
  const target = calls.reduce(
    (last, { n, c }, i) => (n.id === e.module_path && !c.completed ? i : last),
    -1,
  );
  const [index, set] = useState(target);
  const step = calls[index];
  const failed = calls[target];
  const diff =
    failed &&
    inputMismatch(
      failed.n.class,
      failed.n.extra_repr ?? "",
      failed.c.in_shapes[0]?.shape,
    );
  const previous =
    target > 0
      ? calls
          .slice(0, target)
          .reduce((last, item, i) => (item.c.completed ? i : last), -1)
      : -1;

  const active = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    active.current?.scrollIntoView({ block: "nearest" });
  }, []);
  const href =
    editor && e.file && e.line ? editorLink(e.file, e.line, editor) : undefined;
  return (
    <div className="dxGrid">
      <div className="dxTrace">
        <h3>{calls.length ? "Execution trace" : "Source location"}</h3>
        {!calls.length && (
          <>
            <code>{source(e) || "Location unavailable"}</code>
            <p>No forward calls recorded.</p>
          </>
        )}
        {calls.map(({ n, c }, i) => (
          <button
            key={i}
            ref={i === target ? active : null}
            aria-pressed={i === index}
            onClick={() => set(i)}
          >
            {c.completed ? (
              <CheckCircle2 />
            ) : i === target ? (
              <TriangleAlert />
            ) : (
              <CircleDashed />
            )}
            <span>
              {n.id || "root"}
              <small>
                {n.class} · #{c.exec_index} ·{" "}
                {c.completed
                  ? "completed"
                  : i === target
                    ? "error"
                    : "incomplete"}
              </small>
            </span>
          </button>
        ))}
      </div>
      <div className="dxInfo">
        <small>
          {d.origin}
          {e.module_path != null && " · " + (e.module_path || "root")}
        </small>
        <h2>{d.title}</h2>
        {href ? <a href={href}>{source(e)} ↗</a> : <code>{source(e)}</code>}
        <p>{d.summary}</p>
        {d.rows.length > 0 && (
          <dl>
            {d.rows.map(([key, val], i) => (
              <div key={i}>
                <dt>{key}</dt>
                <dd>{val}</dd>
              </div>
            ))}
          </dl>
        )}
        <h3>What went wrong</h3>
        <p>{d.check}</p>
        {diff && (
          <section className="dxStep dxCompare" aria-label="Input comparison">
            <strong>
              {failed.n.id || "root"} · {failed.n.class}
            </strong>
            <p>
              Axis {diff.axis} has {Math.abs(diff.delta)}{" "}
              {diff.delta > 0 ? "extra" : "missing"} {diff.unit}
              {Math.abs(diff.delta) === 1 ? "" : "s"}.
            </p>
            {[diff.actual, diff.expected].map((dims, row) => (
              <div key={row}>
                <span>{row ? "Expected" : "Received"}</span>
                {dims.map((dim, i) => (
                  <code key={i} className={i === diff.axis ? "different" : ""}>
                    {dim}
                  </code>
                ))}
              </div>
            ))}
            <small>
              Axes start at 0. Only the {diff.unit} count is compared.
            </small>
          </section>
        )}
        {previous >= 0 && (
          <div className="dxJump">
            <small>Call order · modules may be on different branches</small>
            <button
              aria-pressed={index === previous}
              onClick={() => set(previous)}
            >
              Previous completed call · {calls[previous].n.id || "root"}
            </button>
            <button aria-pressed={index === target} onClick={() => set(target)}>
              Failed call · {failed.n.id || "root"}
            </button>
          </div>
        )}
        {step && (
          <div className="dxStep">
            <strong>
              {step.n.id || "root"} · {step.n.class}
            </strong>
            <p>
              Input　<code>{tensors(step.c.in_shapes)}</code>
            </p>
            Output　<code>{tensors(step.c.out_shapes)}</code>
            {step.n.extra_repr && (
              <p>
                <code>{step.n.extra_repr}</code>
              </p>
            )}
          </div>
        )}
        <details>
          <summary>Technical details</summary>
          <pre>
            {e.type}
            {"\n"}
            {e.message}
            {"\n"}
            {e.file}
            {e.line ? ":" + e.line : ""}
          </pre>
          {e.hint && <p>Inspector hint · {e.hint}</p>}
        </details>
      </div>
    </div>
  );
}
