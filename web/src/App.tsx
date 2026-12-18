import { useEffect, useMemo, useReducer, useRef, useState } from "react";
import {
  Layers3,
  FolderOpen,
  Search,
  ChevronsDownUp,
  ChevronsUpDown,
  PanelRight,
  Moon,
  Sun,
  ExternalLink,
  ChevronDown,
  ChevronUp,
  TriangleAlert,
  X,
} from "lucide-react";
import { samples, example, type Sample } from "./data";
import { start, reduce, readResult, visible, all, match } from "./state/store";
import type { Result } from "./generated/result";
import { Outline } from "./components/Outline";
import { Inspector } from "./components/Inspector";
import { count } from "./components/Card";
import "./style.css";
import { live, useLive, type Snapshot } from "./live";

type Inspection = { ticket: number; name: string; id: string; result: Result };
export function App() {
  const [saved, setModel] = useState<Inspection>();
  const [notice, report] = useState("");
  const [dark, theme] = useState(false);
  const input = useRef<HTMLInputElement>(null),
    seq = useRef(0);
  async function load(id: Sample, file?: File) {
    const ticket = ++seq.current;
    report("");
    try {
      const result = file
        ? readResult(JSON.parse(await file.text()))
        : await example(id);
      if (ticket === seq.current)
        setModel({
          ticket,
          name: file?.name ?? samples[id],
          id: file ? "local" : id,
          result,
        });
    } catch {
      if (ticket === seq.current)
        report(
          "Could not open the result. Choose an unmodified JSON file from nwb inspect --json (schema 0.2).",
        );
    }
  }
  useEffect(() => {
    if (!live) void load("grain_net");
  }, []);
  const { snapshot, offline } = useLive();
  const [partial, setPartial] = useState(false);
  const failed = !!snapshot?.result?.error;
  const retained = !!(failed && snapshot?.last_good);
  const showPartial = retained && partial && !!snapshot?.result?.root;
  useEffect(() => setPartial(false), [snapshot?.revision]);
  const current = showPartial
    ? snapshot?.result
    : (snapshot?.last_good ?? snapshot?.result);
  const model = live
    ? current && snapshot
      ? { name: snapshot.name, ticket: 0, id: "live", result: current }
      : undefined
    : saved;
  return (
    <div className={"app" + (dark ? " dark" : "")}>
      <header>
        <div className="brand">
          <Layers3 />
          Neural Workbench
        </div>
        <span className="slash">/</span>
        {live ? (
          <>
            <span className="liveName">{snapshot?.name}</span>
            <div className="spacer" />
            <span role="status" className="liveStatus">
              {offline
                ? "Reconnecting…"
                : snapshot?.status === "ok"
                  ? "Live"
                  : snapshot?.status === "running"
                    ? "Inspecting…"
                    : snapshot?.status === "timeout"
                      ? "Timed out"
                      : failed
                        ? "Error"
                        : "Connecting…"}
            </span>
          </>
        ) : (
          <>
            <select
              aria-label="Model"
              value={model?.id ?? "grain_net"}
              onChange={(e) => load(e.target.value as Sample)}
            >
              {model?.id === "local" && (
                <option value="local">{model.name}</option>
              )}
              {Object.entries(samples).map(([id, name]) => (
                <option key={id} value={id}>
                  {name}
                </option>
              ))}
            </select>
            <div className="spacer" />
            <a
              href="./prototype.html"
              target="_blank"
              rel="noreferrer"
              title="Open v9 sample views"
            >
              Design demo <ExternalLink />
            </a>
            <button className="open" onClick={() => input.current?.click()}>
              <FolderOpen />
              Open JSON
            </button>
            <input
              type="file"
              accept=".json,application/json"
              hidden
              ref={input}
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void load("grain_net", file);
                e.target.value = "";
              }}
            />
          </>
        )}
        <button
          aria-label="Switch theme"
          title="Switch theme"
          onClick={() => theme(!dark)}
        >
          {dark ? <Sun /> : <Moon />}
        </button>
      </header>
      {notice && (
        <div className="notice" role="alert">
          {notice}
          <button aria-label="Dismiss" onClick={() => report("")}>
            <X />
          </button>
        </div>
      )}
      {retained && snapshot?.result?.error && (
        <div className="liveFailure" role="alert">
          <TriangleAlert />
          <div>
            <b>
              {showPartial ? "Partial result" : "Last successful model"} ·{" "}
              {snapshot.result.error.module_path != null &&
                "Module " +
                  (snapshot.result.error.module_path || "root") +
                  " · "}
              {snapshot.result.error.type}
            </b>{" "}
            {snapshot.result.error.message}
            <small>
              {snapshot.result.error.file}
              {snapshot.result.error.line
                ? ":" + snapshot.result.error.line
                : ""}{" "}
              {snapshot.result.error.hint}
            </small>
          </div>
          {snapshot.result.root && (
            <button onClick={() => setPartial(!partial)}>
              {showPartial ? "Last good model" : "Inspect partial result"}
            </button>
          )}
        </div>
      )}
      {model ? (
        <Workspace
          key={model.ticket}
          model={model}
          snapshot={snapshot}
          stale={retained && !showPartial}
        />
      ) : (
        <p className="loading">
          {live
            ? "Waiting for the first local inspection…"
            : "Loading inspection…"}
        </p>
      )}
    </div>
  );
}

function Workspace({
  model,
  snapshot,
  stale,
}: {
  model: Inspection;
  snapshot?: Snapshot;
  stale: boolean;
}) {
  const { name, result } = model;
  const [s, dispatch] = useReducer(reduce, result, start);
  useEffect(() => {
    dispatch({ type: "load", result });
  }, [result]);
  const [panel, setPanel] = useState(() => window.innerWidth > 760);
  const [cursor, setCursor] = useState(0);
  const [jump, requestJump] = useState(0);
  const nodes = useMemo(() => (result.root ? all(result.root) : []), [result]);
  const rows = useMemo(() => visible(s), [s.open, s.result]);
  const hits = rows.filter((r) => match(r.node, s.query));
  const root = result.root,
    err = result.error;
  const selected = nodes.find((n) => n.id === s.selected) ?? root;
  const focus = s.query
    ? (hits[cursor % hits.length]?.node.id ?? "")
    : s.selected;
  function find(q: string) {
    const next = reduce(s, { type: "search", id: q });
    const first = visible(next).find((r) => match(r.node, q));
    dispatch({ type: "search", id: q });
    if (first) dispatch({ type: "select", id: first.node.id });
    setCursor(0);
  }
  function step(by: number) {
    if (!hits.length) return;
    const i = (cursor + by + hits.length) % hits.length;
    setCursor(i);
    dispatch({ type: "select", id: hits[i].node.id });
  }
  return (
    <>
      <div
        id="workspace"
        className={(panel && root ? "withPanel" : "") + (stale ? " stale" : "")}
      >
        <main>
          <div className="head">
            <div>
              <h1>
                <button
                  onClick={() => {
                    find("");
                    dispatch({ type: "select", id: "" });
                    setPanel(true);
                    requestJump((v) => v + 1);
                  }}
                >
                  {name}
                </button>
              </h1>
              {root && (
                <small>
                  {count(nodes.length - 1)} modules　·　
                  {root.call_count ? "Forward trace" : "Structure only"}
                </small>
              )}
            </div>
            {root && (
              <div className="summary">
                <strong>{count(root.param_count)}</strong>
                <small>Total parameters</small>
              </div>
            )}
          </div>
          {!panel && result.warnings.length > 0 && (
            <button className="warn" onClick={() => setPanel(true)}>
              <TriangleAlert />
              View {result.warnings.length} inspection warning(s)
            </button>
          )}
          {err && !snapshot?.last_good && (
            <div className="failure" role="alert">
              <TriangleAlert />
              <div>
                <b>
                  {err.module_path != null
                    ? "Module " + (err.module_path || "root") + " · "
                    : ""}
                  {err.type}
                </b>{" "}
                {err.message}
                <small>
                  {err.file}
                  {err.line ? ":" + err.line : ""} {err.hint}
                </small>
              </div>
              {err.module_path != null && (
                <button
                  onClick={() => {
                    dispatch({ type: "failure" });
                    setPanel(true);
                    requestJump((v) => v + 1);
                  }}
                >
                  Locate
                </button>
              )}
            </div>
          )}
          {root && (
            <>
              <div className="tools">
                <div className="search">
                  <Search />
                  <input
                    type="search"
                    aria-label="Search layers"
                    placeholder="Search layers"
                    value={s.query}
                    onChange={(e) => find(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") step(e.shiftKey ? -1 : 1);
                      if (e.key === "Escape") find("");
                    }}
                  />
                  {s.query && (
                    <>
                      <small>
                        {hits.length ? (cursor % hits.length) + 1 : 0}/
                        {hits.length}
                      </small>
                      <button
                        aria-label="Previous match"
                        onClick={() => step(-1)}
                      >
                        <ChevronUp />
                      </button>
                      <button aria-label="Next match" onClick={() => step(1)}>
                        <ChevronDown />
                      </button>
                    </>
                  )}
                </div>
                <div className="spacer" />
                <button
                  title="Expand all"
                  aria-label="Expand all"
                  onClick={() => dispatch({ type: "expand" })}
                >
                  <ChevronsUpDown />
                  <span>Expand all</span>
                </button>
                <button
                  title="Collapse all"
                  aria-label="Collapse all"
                  onClick={() => dispatch({ type: "collapse" })}
                >
                  <ChevronsDownUp />
                  <span>Collapse all</span>
                </button>
                <button
                  aria-label="Inspector"
                  aria-pressed={panel}
                  title="Inspector"
                  onClick={() => setPanel(!panel)}
                >
                  <PanelRight />
                </button>
              </div>
              <div className="cols">
                <span>Layer</span>
                <span>Input → Output</span>
                <span>Parameters</span>
              </div>
              <Outline
                rows={rows}
                state={s}
                focus={focus}
                jump={jump}
                send={(a) => {
                  dispatch(a);
                  if (a.type === "select") {
                    const i = hits.findIndex((r) => r.node.id === a.id);
                    if (i >= 0) setCursor(i);
                    else if (s.query) find("");
                    setPanel(true);
                  }
                }}
              />
            </>
          )}
        </main>
        {selected && panel && (
          <div className="panel">
            <button
              className="close"
              aria-label="Close inspector"
              onClick={() => setPanel(false)}
            >
              <X />
            </button>
            <Inspector
              node={selected}
              result={result}
              editor={snapshot?.editor}
            />
          </div>
        )}
      </div>
      <footer>
        <i />
        {live
          ? "Local session"
          : model.id === "local"
            ? "Local file"
            : "Saved inspection"}
        　/　
        {result.loaded_files[0] ?? name}
        <div className="spacer" />
        {snapshot?.duration_ms != null && (
          <span>
            Run {snapshot.revision} · {(snapshot.duration_ms / 1000).toFixed(2)}{" "}
            s
          </span>
        )}
        Schema {result.schema_version}
      </footer>
    </>
  );
}
