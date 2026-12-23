import { useEffect, useRef, useState, useMemo, useId } from "react";
import { RotateCcw, Axis3d, Tags, ZoomIn, ZoomOut } from "lucide-react";
import {
  groupKeys,
  modes,
  type Mode,
  draw,
  initial,
  type Layer,
  type Hit,
} from "./scene";
import type { Props } from "./ModelViews";
import { shape, count } from "./Card";
import "./volume.css";

function Detail({
  layer: l,
  close,
  result,
}: {
  layer: Layer;
  close: () => void;
  result: Props["result"];
}) {
  const id = useId(),
    { n, out, input } = l,
    t = out[0],
    dims = t?.shape ?? [];
  const elements = dims.reduce((v, d) => v * d, 1);
  const cols = dims.at(-1) ?? 1,
    rows = dims.length >= 3 ? dims.at(-2)! : 1;
  const u = Math.min(96, cols),
    v = Math.min(64, rows),
    step = Math.min(260 / u, 118 / v, 30);
  const bits =
    Number(t?.dtype.match(/(8|16|32|64|128)$/)?.[1]) ||
    (t?.dtype === "bool" ? 8 : 0);
  const facts = [
    ["Input", shape(input)],
    ["Output", shape(out)],
    ["Parameters", count(n.param_count)],
    ...(t
      ? [
          ["Output dtype", t.dtype],
          ["Elements", count(elements)],
          ...(bits
            ? [["Tensor size", count((elements * bits) / 8) + " B"]]
            : []),
        ]
      : []),
    ...n.own_params.map((p) => [p.name, p.shape.join(" × ") + " · " + p.dtype]),
  ];
  return (
    <section className="volumeDetail" aria-label="Layer details" key={l.order}>
      <div className="vLine">
        <small>
          {l.order >= 0 ? "Call " + (l.order + 1) : "Structure"} · {n.class}
        </small>
        <button onClick={close}>Back to 3D ×</button>
      </div>
      <h2>{n.id || n.class}</h2>
      {t && elements > 0 ? (
        <div className="vPlate">
          <svg viewBox="0 0 300 132" aria-hidden="true">
            <defs>
              <pattern
                id={id}
                width={step}
                height={step}
                patternUnits="userSpaceOnUse"
              >
                <rect
                  width={step * 0.82}
                  height={step * 0.82}
                  fill="currentColor"
                  rx={step * 0.1}
                  opacity=".78"
                />
              </pattern>
            </defs>
            <g
              transform={`translate(${(300 - u * step) / 2} ${(132 - v * step) / 2})`}
            >
              <rect width={u * step} height={v * step} fill={`url(#${id})`} />
            </g>
          </svg>
          <small>
            {dims.length >= 3
              ? rows + " × " + cols + " slice"
              : cols + " values"}{" "}
            · schematic{cols > u || rows > v ? " (condensed)" : ""}
          </small>
        </div>
      ) : (
        <p>{t ? "Empty output" : "No output tensor recorded"}</p>
      )}
      {n.extra_repr && <p>{n.extra_repr}</p>}
      {result.checks
        ?.filter(
          (c) =>
            c.module_path === n.id && ["warning", "error"].includes(c.status),
        )
        .map((c, i) => (
          <p className="vIssue" key={i}>
            {c.message}
          </p>
        ))}
      {result.error?.module_path === n.id && !result.checks?.length && (
        <p className="vIssue">{result.error.message}</p>
      )}
      {out.length > 1 && (
        <small>Grid and size figures describe the first output.</small>
      )}
      {facts.map(([key, value], i) => (
        <div className="vFact" key={i}>
          <small>{key}</small>
          <code>{value}</code>
        </div>
      ))}
    </section>
  );
}

function modelLayers(nodes: Props["nodes"], result: Props["result"]) {
  const failed = new Set(
    result.checks
      ?.filter((c) => c.status === "error")
      .map((c) => c.module_path),
  );
  const traced = nodes.some((n) => n.calls.length);
  return nodes
    .flatMap((n) => {
      const error = failed.has(n.id) || result.error?.module_path === n.id;
      const label = n.id || n.class;
      if (traced && n.calls.length)
        return n.calls.map((c) => ({
          n,
          error,
          label,
          input: c.in_shapes,
          out: c.out_shapes,
          order: c.exec_index,
        }));
      return [
        { n, error, label, input: n.in_shapes, out: n.out_shapes, order: -1 },
      ];
    })
    .sort(
      (a, b) =>
        (a.order < 0 ? Infinity : a.order) - (b.order < 0 ? Infinity : b.order),
    );
}
export function VolumeView({ nodes, result, selected, pick, jump }: Props) {
  const layers = useMemo(() => modelLayers(nodes, result), [nodes, result]);
  const canvas = useRef<HTMLCanvasElement>(null),
    track = useRef<HTMLDivElement>(null);
  const camera = useRef(initial()),
    hits = useRef<Hit[]>([]),
    hover = useRef(-1);
  const redraw = useRef(() => {});
  const [focus, setFocus] = useState(false),
    [playing, setPlaying] = useState(false),
    [labels, setLabels] = useState<Mode>("Adaptive"),
    [expanded, expand] = useState(""),
    [menu, showMenu] = useState(false),
    [tip, setTip] = useState<{ l: Layer; x: number; y: number } | null>(null),
    [spread, setSpread] = useState(1),
    [speed, setSpeed] = useState(1);
  const [call, setCall] = useState<number | null>(null);
  const groups = useMemo(() => groupKeys(layers), [layers]);
  function clearTip() {
    setTip(null);
    hover.current = -1;
  }
  const pos = layers.findIndex((l) => l.n.id === selected && l.order === call);
  const sel =
    pos >= 0
      ? pos
      : Math.max(
          0,
          layers.findIndex((l) => l.n.id === selected),
        );
  const layer = layers[sel];
  const lastJump = useRef(jump);
  const inspected = useRef(false);
  const traced = layers.some((l) => l.order >= 0);
  const canPlay = traced && layers.filter((l) => l.order >= 0).length > 1;
  const [spinning, spin] = useState(false);
  function stop() {
    camera.current.rate = 0;
    camera.current.paused = true;
    spin(false);
    redraw.current();
  }
  function inspect(j: number) {
    clearTip();
    const c = camera.current;
    c.x = c.y = 0;
    c.zoom = 1;
    if (!c.paused) {
      c.rate = c.rate || 0.45;
      spin(true);
    }
    inspected.current = true;
    setCall(layers[j].order);
    pick(layers[j].n.id);
    setFocus(true);
  }
  function preset(side: boolean) {
    camera.current = {
      ...initial(),
      yaw: side ? 0.12 : 0.56,
      pitch: side ? 0.04 : 0.31,
      paused: true,
    };
    spin(false);
    setFocus(false);
    setSpread(1);
    redraw.current();
  }
  function zoom(factor: number) {
    clearTip();
    const c = camera.current;
    c.zoom = Math.max(0.25, Math.min(16, c.zoom * factor));
    redraw.current();
  }
  useEffect(() => {
    if (jump !== lastJump.current && !inspected.current) {
      setCall(null);
      setFocus(true);
    }
    lastJump.current = jump;
    inspected.current = false;
  }, [jump]);
  useEffect(() => {
    setCall(null);
    setFocus(false);
    setPlaying(
      canPlay && !matchMedia("(prefers-reduced-motion: reduce)").matches,
    );
    spin(false);
    camera.current = initial();
    clearTip();
    redraw.current();
  }, [layers, canPlay]);
  useEffect(() => {
    const el = track.current?.querySelector<HTMLButtonElement>(
      "[aria-pressed=true]",
    );
    if (el && track.current)
      track.current.scrollLeft =
        el.offsetLeft - track.current.clientWidth / 2 + el.offsetWidth / 2;
  }, [sel, layers]);
  useEffect(() => {
    const el = canvas.current!;
    const dark = el.closest(".app");
    let frame = 0,
      last = performance.now();
    function render() {
      cancelAnimationFrame(frame);
      const c = camera.current,
        now = performance.now(),
        dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      if (playing) c.clock += dt * speed * 1.45;
      if (hover.current < 0) c.yaw += dt * c.rate;
      hits.current = draw(
        el,
        layers,
        c,
        sel,
        hover.current,
        focus,
        spread,
        labels,
        groups,
        expanded,
        playing,
      );
      if (c.rate || playing) frame = requestAnimationFrame(render);
    }
    redraw.current = render;
    const resize = new ResizeObserver(render);
    resize.observe(el);
    const theme = new MutationObserver(render);
    if (dark)
      theme.observe(dark, { attributes: true, attributeFilter: ["class"] });
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      zoom(e.deltaY < 0 ? 1.1 : 0.91);
    };
    el.addEventListener("wheel", wheel, { passive: false });
    render();
    return () => {
      cancelAnimationFrame(frame);
      resize.disconnect();
      theme.disconnect();
      el.removeEventListener("wheel", wheel);
    };
  }, [layers, sel, focus, spread, labels, groups, expanded, playing, speed]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (
        e.ctrlKey ||
        e.metaKey ||
        e.altKey ||
        (e.target as HTMLElement)?.matches(
          "input,select,textarea,[contenteditable=true]",
        ) ||
        document.querySelector("dialog[open]")
      )
        return;
      if (e.key === "Escape") {
        showMenu(false);
        setFocus(false);
      }
      if (e.key.toLowerCase() === "s") stop();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  function hit(e: React.PointerEvent<HTMLCanvasElement>) {
    const c = e.currentTarget,
      r = c.getBoundingClientRect(),
      g = c.getContext("2d")!;
    const x = ((e.clientX - r.left) * c.width) / r.width,
      y = ((e.clientY - r.top) * c.height) / r.height;
    for (let k = hits.current.length - 1; k >= 0; k--) {
      const [path] = hits.current[k];
      if (g.isPointInPath(path, x, y)) return hits.current[k];
    }
    return undefined;
  }
  const drag = useRef<{
    x: number;
    y: number;
    pan: boolean;
    px: number;
    t: number;
    v: number;
    moved: boolean;
    start: ReturnType<typeof initial>;
  } | null>(null);
  const first =
    layers.length > 500
      ? Math.max(0, Math.min(sel - 100, layers.length - 201))
      : 0;
  const strip = layers.length > 500 ? layers.slice(first, first + 201) : layers;
  return (
    <section
      className="volumes"
      data-orbit={spinning}
      aria-label="3D module explorer"
    >
      <div className="vTop">
        <strong>{traced ? "Feature maps" : "Module structure"}</strong>
        <div className="vTools">
          <button
            title="Reset camera"
            aria-label="Reset camera"
            onClick={() => preset(false)}
          >
            <RotateCcw />
          </button>
          <button
            title="Side view"
            aria-label="Side view"
            onClick={() => preset(true)}
          >
            <Axis3d />
          </button>
          <div
            className="vLabelPicker"
            onBlur={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget)) showMenu(false);
            }}
          >
            <button
              title={"Layer labels · " + labels}
              aria-label="Layer labels"
              aria-expanded={menu}
              aria-pressed={labels !== "Off"}
              onClick={() => showMenu(!menu)}
            >
              <Tags />
            </button>
            {menu && (
              <div className="vOptions">
                <strong>Layer labels</strong>
                {modes.map((m) => (
                  <button
                    key={m}
                    aria-pressed={m === labels}
                    onClick={() => {
                      setLabels(m);
                      expand("");
                      showMenu(false);
                    }}
                  >
                    {m}
                  </button>
                ))}
              </div>
            )}
          </div>
          <button aria-label="Zoom out" onClick={() => zoom(0.85)}>
            <ZoomOut />
          </button>
          <button aria-label="Zoom in" onClick={() => zoom(1.18)}>
            <ZoomIn />
          </button>
        </div>
      </div>
      <div className="vStage">
        <canvas
          ref={canvas}
          tabIndex={0}
          aria-label="Drag to rotate, flick to orbit, S to stop, Shift-drag to pan. Arrow keys select a layer."

          onPointerDown={(e) => {
            const c = camera.current;
            clearTip();
            drag.current = {
              x: e.clientX,
              y: e.clientY,
              px: e.clientX,
              pan: e.shiftKey,
              t: e.timeStamp,
              v: 0,
              moved: false,
              start: { ...c },
            };
            c.rate = 0;
            spin(false);
            e.currentTarget.setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            const d = drag.current,
              c = camera.current;
            if (!d) {
              const target = hit(e),
                j = target?.[1] ?? -1;
              if (
                !focus &&
                j >= 0 &&
                !target?.[2] &&
                e.pointerType === "mouse"
              ) {
                const r = e.currentTarget.getBoundingClientRect(),
                  x = e.clientX - r.left,
                  y = e.clientY - r.top;
                setTip({
                  l: layers[j],
                  x: Math.max(2, x + 248 > r.width ? x - 246 : x + 14),
                  y: Math.max(2, Math.min(r.height - 170, y + 12)),
                });
              } else setTip(null);
              if (j !== hover.current) {
                hover.current = target?.[2] ? -1 : j;
                e.currentTarget.style.cursor = j < 0 ? "grab" : "pointer";
                redraw.current();
              }
              return;
            }
            const dx = e.clientX - d.x,
              dy = e.clientY - d.y;
            if (!d.moved && Math.hypot(dx, dy) < 5) return;
            d.moved = true;
            d.v = (e.clientX - d.px) / Math.max(8, e.timeStamp - d.t);
            d.px = e.clientX;
            d.t = e.timeStamp;
            if (d.pan) {
              c.x = d.start.x + dx;
              c.y = d.start.y + dy;
            } else {
              c.yaw = d.start.yaw + dx * 0.008;
              c.pitch = Math.max(
                -1.35,
                Math.min(1.35, d.start.pitch + dy * 0.006),
              );
            }
            redraw.current();
          }}
          onPointerUp={(e) => {
            const d = drag.current;
            if (!d) return;
            drag.current = null;
            if (!d.moved) {
              const target = hit(e),
                j = target?.[1] ?? -1,
                key = target?.[2];
              if (key) {
                expand(key === expanded ? "" : key);
                camera.current.rate = d.start.rate;
                spin(!!d.start.rate);
                redraw.current();
                return;
              }
              if (j >= 0) {
                inspect(j);
                return;
              }
            }
            if (
              d.moved &&
              !d.pan &&
              Math.abs(d.v) > 0.32 &&
              e.timeStamp - d.t < 110
            ) {
              const c = camera.current;
              c.rate =
                Math.sign(d.v) * Math.min(1.2, 0.35 + Math.abs(d.v) * 0.35);
              c.paused = false;
              spin(true);
              redraw.current();
            } else stop();
          }}
          onPointerCancel={() => {
            drag.current = null;
            stop();
          }}
          onPointerLeave={() => {
            clearTip();
            redraw.current();
          }}
          onKeyDown={(e) => {
            if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
              e.preventDefault();
              inspect(
                (sel + (e.key === "ArrowLeft" ? -1 : 1) + layers.length) %
                  layers.length,
              );
            }
            if (e.key === "Enter") inspect(sel);
          }}
        />
        {tip && !focus && (
          <div
            role="tooltip"
            className="vTooltip"
            style={{ left: tip.x, top: tip.y }}
          >
            <strong>{tip.l.n.class}</strong>
            <code>{tip.l.label}</code>
            {[
              ["Input", shape(tip.l.input)],
              ["Output", shape(tip.l.out)],
              ["Parameters", count(tip.l.n.param_count)],
            ].map(([k, v]) => (
              <div key={k}>
                {k}
                <code>{v}</code>
              </div>
            ))}
            <small>{tip.l.n.extra_repr}</small>
          </div>
        )}
        {focus && (
          <Detail layer={layer} result={result} close={() => setFocus(false)} />
        )}
      </div>
      <div className="vDock">
        <div className="vStats">
          {[
            [layer.n.class, layer.label],
            ["Input", shape(layer.input)],
            ["Output", shape(layer.out)],
            ["Parameters", count(layer.n.param_count)],
          ].map(([title, value], i) => (
            <div key={i}>
              <small>{title}</small>
              <strong title={value}>{value}</strong>
            </div>
          ))}
        </div>
        <div ref={track} className="vTrack">
          {strip.map((l, i) => (
            <button
              key={first + i}
              aria-label={l.label + " · " + l.n.class + " · " + (first + i + 1)}
              title={l.label + " · " + l.n.class}
              data-path={l.n.id}
              className={l.error ? "vError" : ""}
              aria-pressed={first + i === sel}
              onClick={() => inspect(first + i)}
            >
              {String(first + i + 1).padStart(2, "0")}
            </button>
          ))}
        </div>
        <div className="vLine">
          {playing && (
            <>
              <select
                aria-label="Flow speed"
                value={speed}
                onChange={(e) => setSpeed(+e.target.value)}
              >
                {[0.5, 1, 2].map((s) => (
                  <option key={s} value={s}>
                    {s}×
                  </option>
                ))}
              </select>
            </>
          )}
          <button onClick={() => (focus ? setFocus(false) : inspect(sel))}>
            {focus ? "Back" : "Inspect"}
          </button>
          <small className="vHint">
            {spinning
              ? "S to stop orbit"
              : traced
                ? "Call order · schematic"
                : "Structure only"}
          </small>
          <label>
            Spacing{" "}
            <input
              type="range"
              aria-label="Layer spacing"
              min=".8"
              max="1.7"
              step=".05"
              value={spread}
              onChange={(e) => setSpread(+e.target.value)}
            />
          </label>
        </div>
      </div>
    </section>
  );
}
