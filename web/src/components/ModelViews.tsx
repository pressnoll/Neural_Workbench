import { useEffect, useMemo, useRef, useState } from "react";
import { Box, Network, ListTree } from "lucide-react";
import type { Node, Result } from "../generated/result";
import { shape, count } from "./Card";
import "./views.css";

const modes = { Architecture: ListTree, "2D": Network, "3D": Box };
export type Mode = keyof typeof modes;
export function ViewPicker({
  mode,
  set,
}: {
  mode: Mode;
  set: (m: Mode) => void;
}) {
  return (
    <div className="viewPicker" role="group" aria-label="Model view">
      {(Object.keys(modes) as Mode[]).map((key) => {
        const Icon = modes[key];
        return (
          <button
            key={key}
            aria-pressed={key === mode}
            onClick={() => set(key)}
          >
            <Icon size={15} />
            {key}
          </button>
        );
      })}
    </div>
  );
}
export type Props = {
  nodes: Node[];
  result: Result;
  selected: string;
  pick: (id: string) => void;
  jump: number;
};
function color(n: Node, result: Result) {
  if (
    result.error?.module_path === n.id ||
    result.checks?.some((c) => c.module_path === n.id && c.status === "error")
  )
    return "var(--red)";
  if (
    result.checks?.some((c) => c.module_path === n.id && c.status === "warning")
  )
    return "#c88925";
  if (n.children.length) return "var(--blue)";
  if (/conv|linear|embedding/i.test(n.class)) return "#3785dc";
  if (/norm|pool/i.test(n.class)) return "#189b91";
  return "#9564ce";
}
type Place = { node: Node; x: number; y: number; parent?: Place };
function positions(root: Node) {
  const list: Place[] = [];
  let leaf = 0;
  function visit(node: Node, x: number, parent?: Place): Place {
    const p: Place = { node, x, y: 0, parent };
    list.push(p);
    const kids = node.children.map((c) => visit(c, x + 220, p));
    p.y = kids.length
      ? (kids[0].y + kids[kids.length - 1].y) / 2
      : leaf++ * 84 + 16;
    return p;
  }
  visit(root, 16);
  return {
    list,
    width: list.reduce((a, p) => Math.max(a, p.x + 192), 0),
    height: leaf * 84 + 16,
  };
}
export function MapView({ nodes, result, selected, pick, jump }: Props) {
  const layout = useMemo(() => positions(nodes[0]), [nodes]);
  const frame = useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = useState(1);
  const [scroll, setScroll] = useState(0);
  const [height, setHeight] = useState(600);
  useEffect(() => {
    const el = frame.current!;
    const observer = new ResizeObserver(() => setHeight(el.clientHeight));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const el = frame.current!,
      p = layout.list.find((p) => p.node.id === selected);
    if (!p) return;
    el.scrollTo({
      left: (p.x + 88) * zoom - el.clientWidth / 2,
      top: (p.y + 32) * zoom - el.clientHeight / 2,
    });
    setScroll(el.scrollTop);
  }, [layout, selected, jump, zoom, height]);
  const onScreen = (p: Place) =>
    p.y * zoom > scroll - 180 && p.y * zoom < scroll + height + 120;
  return (
    <>
      <div className="mapBar">
        <span>Module hierarchy</span>
        <button
          aria-label="Zoom out"
          disabled={zoom <= 0.4}
          onClick={() => setZoom(Math.max(0.4, zoom - 0.2))}
        >
          −
        </button>
        <button aria-label="Reset zoom" onClick={() => setZoom(1)}>
          {Math.round(zoom * 100)}%
        </button>
        <button
          aria-label="Zoom in"
          disabled={zoom >= 1.6}
          onClick={() => setZoom(Math.min(1.6, zoom + 0.2))}
        >
          +
        </button>
      </div>
      <div
        ref={frame}
        className="layerMap"
        onScroll={(e) => setScroll(e.currentTarget.scrollTop)}
      >
        <div
          style={{
            position: "relative",
            overflow: "hidden",
            width: layout.width * zoom,
            height: layout.height * zoom,
          }}
        >
          <div
            style={{
              transform: "scale(" + zoom + ")",
              transformOrigin: "0 0",
              position: "absolute",
              width: layout.width,
              height: layout.height,
            }}
          >
            <svg width={layout.width} height={layout.height} aria-hidden="true">
              {layout.list.map(({ node, x, y, parent }) => {
                if (
                  !parent ||
                  Math.max(y, parent.y) * zoom < scroll - 150 ||
                  Math.min(y, parent.y) * zoom > scroll + height + 120
                )
                  return null;
                const active =
                  node.id === selected || selected.startsWith(node.id + ".");
                return (
                  <path
                    key={node.id}
                    d={`M${x - 44} ${parent.y + 32} C${x - 16} ${parent.y + 32} ${x - 28} ${y + 32} ${x} ${y + 32}`}
                    stroke={active ? "var(--blue)" : "var(--muted)"}
                    opacity={active ? 1 : 0.35}
                    fill="none"
                    strokeWidth={active ? 2 : 1}
                  />
                );
              })}
            </svg>
            {layout.list.filter(onScreen).map(({ node: n, x, y }) => (
              <button
                key={n.id}
                className="layerTile"
                data-path={n.id}
                aria-pressed={selected === n.id}
                title={(n.id || n.class) + " · " + shape(n.out_shapes)}
                style={{ left: x, top: y, borderLeftColor: color(n, result) }}
                onClick={() => pick(n.id)}
              >
                <strong>
                  {n.id ? n.id.split(".").pop() + " · " : ""}
                  {n.class}
                </strong>
                <small>
                  {n.out_shapes.length
                    ? shape(n.out_shapes)
                    : count(n.param_count) + " parameters"}
                </small>
              </button>
            ))}
          </div>
        </div>
      </div>
    </>
  );
}

export { VolumeView } from "./VolumeView";
