// V9 orthographic feature-map projection. Spacing indicates order, not dataflow.
import type { Node, TensorInfo } from "../generated/result";
export type Layer = {
  n: Node;
  input: TensorInfo[];
  out: TensorInfo[];
  order: number;
  label: string;
  error: boolean;
};
export const initial = () => ({
  yaw: 0.56,
  pitch: 0.31,
  zoom: 1,
  x: 0,
  y: 0,
  rate: 0,
  clock: 0,
  paused: matchMedia("(prefers-reduced-motion: reduce)").matches,
});
export type Camera = ReturnType<typeof initial>;
export type Hit = [Path2D, number, string?];
export const modes = [
  "Adaptive",
  "Groups",
  "Layer types",
  "Tensor shapes",
  "Off",
] as const;
export type Mode = (typeof modes)[number];
export function groupKeys(layers: Layer[]) {
  const parents = new Set(
    layers.map((l) => l.n.id.split(".").slice(0, -1).join(".")),
  );
  return layers.map(({ n }) => {
    const [root, index] = n.id.split(".");
    const branch = root + "." + index;
    return index && /^\d+$/.test(index) && parents.has(branch) ? branch : root;
  });
}
export function draw(
  scene: HTMLCanvasElement,
  layers: Layer[],
  camera: Camera,
  sel: number,
  hovered: number,
  focusLayer: boolean,
  spread: number,
  labels: Mode,
  groups: string[],
  expanded: string,
  playing: boolean,
) {
  const hits: Hit[] = [],
    dark = !!scene.closest(".dark");
  const { yaw, pitch, x: offsetX, y: offsetY, zoom, clock } = camera;
  const c = scene,
    w = c.clientWidth,
    h = c.clientHeight,
    D = Math.min(2, window.devicePixelRatio || 1),
    g = c.getContext("2d")!;
  if (!w || !h) return hits;
  if (c.width !== Math.round(w * D) || c.height !== Math.round(h * D)) {
    c.width = Math.round(w * D);
    c.height = Math.round(h * D);
  }
  g.setTransform(D, 0, 0, D, 0, 0);
  g.clearRect(0, 0, w, h);
  const total = layers.length,
    base = Math.max(33, 82 * Math.sqrt(10 / Math.max(10, total))),
    step = Math.min(82, base) * spread,
    center = (total - 1) / 2;
  const colors = layers.map((l) =>
    l.error
      ? dark
        ? "#ff9288"
        : "#cb4145"
      : /conv|linear/i.test(l.n.class)
        ? "#299e91"
        : /pool|flatten/i.test(l.n.class)
          ? "#7386c9"
          : /norm/i.test(l.n.class)
            ? "#45a2bd"
            : /relu|gelu|sigmoid/i.test(l.n.class)
              ? "#79b784"
              : "#67bca5",
  );

  const mid = h / 2,
    sc =
      Math.min(
        w / (Math.max(490, (total - 1) * Math.min(82, base)) + 175),
        h / (330 + (total - 1) * Math.min(82, base) * Math.sin(0.56) * 0.28),
      ) *
      zoom *
      (focusLayer ? 0.31 / spread : 1),
    C = Math.cos(yaw),
    S = Math.sin(yaw),
    P = Math.cos(pitch),
    Q = Math.sin(pitch);
  function point(x: number, y: number, z: number) {
    return [
      (focusLayer ? w * 0.17 : w / 2) + offsetX + sc * (x * C + z * S),
      mid + offsetY + sc * (y * P + (x * S - z * C) * Q),
      x * S * P - z * C * P - y * Q,
    ];
  }
  function line(a: number[], b: number[], color: string, width = 1) {
    g.beginPath();
    g.moveTo(a[0], a[1]);
    g.lineTo(b[0], b[1]);
    g.strokeStyle = color;
    g.lineWidth = width;
    g.stroke();
  }
  function ball(p: number[], r: number, col: string) {
    g.fillStyle = col;
    g.beginPath();
    g.arc(p[0], p[1], r, 0, 7);
    g.fill();
  }
  const planes: {
      X: number;
      r: number;
      d: number;
      j: number;
      z: number;
      face: boolean;
    }[] = [],
    tags: [number[], number][] = [];
  function quad(X: number, r: number, d: number, y = 0, z = 0) {
    const path = new Path2D();
    [
      [-r, -d],
      [-r, d],
      [r, d],
      [r, -d],
    ].forEach(([dy, dz], i) => {
      const p = point(X, y + dy, z + dz);
      path[i ? "lineTo" : "moveTo"](p[0], p[1]);
    });
    path.closePath();
    return path;
  }
  const size = (v: number) => Math.min(105, 20 + 8.5 * Math.sqrt(v));
  const geo = layers.map(({ out }) => {
    const a = out[0]?.shape ?? [],
      vector = a.length > 0 && a.length < 3;
    return {
      r: vector ? size(Math.min(24, a.at(-1)!)) : size(a.at(-2) ?? 24),
      d: vector ? 8 : size(a.at(-1) ?? 24),
      m:
        a.length >= 4
          ? Math.min(8, Math.max(1, Math.ceil(Math.sqrt(a.at(-3)!))))
          : 1,
    };
  });
  // Keep the selected layer and limit inverted-size geometry for very large traces.
  const stride = Math.max(1, Math.ceil(total / 350));
  for (let j = 0; j < total; j++) {
    if (focusLayer && j === sel) continue;
    const x = (j - center) * step,
      { r, d, m } = geo[j],
      p = point(x, 0, 0);
    if (
      p[0] < -160 * sc ||
      p[0] > w + 160 * sc ||
      p[1] < -160 * sc ||
      p[1] > h + 160 * sc
    )
      continue;
    if (j && (!focusLayer || j - 1 !== sel) && step * sc > 4)
      for (const a of [-0.72, 0, 0.72])
        for (const b of [-0.65, 0.65])
          line(
            point(x - step, a * geo[j - 1].r, b * geo[j - 1].d),
            point(x, a * r, b * d),
            "#448f8250",
          );
    const thin = sc < 0.12 && j !== sel && j !== hovered;
    if (thin && j % stride) continue;
    const depth = thin ? 1 : m;
    for (let f = 0; f < depth; f++) {
      const X = x + (f - (depth - 1) / 2) * Math.min(5.2, step / 10);
      planes.push({
        X,
        r,
        d,
        j,
        z: point(X, 0, 0)[2],
        face: S >= 0 ? f === depth - 1 : f === 0,
      });
    }
    tags.push([p, j]);
  }
  planes
    .sort((a, b) => a.z - b.z)
    .forEach(({ X, r, d, j, face }) => {
      const col = layers[j].error
          ? colors[j]
          : j === sel
            ? dark
              ? "#61f4ab"
              : "#00834f"
            : colors[j],
        lit = j === sel || hovered === j,
        q = quad(X, r, d);
      g.globalAlpha =
        hovered >= 0 && j !== hovered ? 0.36 : focusLayer && !lit ? 0.76 : 1;
      g.fillStyle = col + (face ? "57" : "22");
      g.fill(q);
      g.strokeStyle = col + (face ? "ff" : "ae");
      g.lineWidth = face ? 1.6 : 0.8;
      g.stroke(q);
      hits.push([q, j]);
      if (face) {
        if (lit) {
          g.shadowBlur = 14;
          g.shadowColor = col;
          g.strokeStyle = "#e1ffff";
          g.stroke(quad(X, r + 4, d + 4));
          g.shadowBlur = 0;
        }
        const vector = d === 8,
          count =
            sc < 0.16
              ? 1
              : vector
                ? Math.min(14, Math.max(1, layers[j].out[0]?.shape.at(-1) ?? 1))
                : r < 42
                  ? 4
                  : 9;
        for (let a = 0; a < count; a++)
          for (let b = 0; b < (vector ? 1 : count); b++) {
            const y = r * (((a + 0.5) * 2) / count - 1),
              z = vector ? 0 : d * (((b + 0.5) * 2) / count - 1);
            if (vector) {
              ball(
                point(X, y, z),
                Math.max(1, sc * (count <= 5 ? 5 : 2.6)),
                col,
              );
              continue;
            }
            const cell = quad(X, (r / count) * 0.78, (d / count) * 0.78, y, z);
            g.fillStyle =
              col +
              ["24", "52", "8b", "36", "aa"][(a * 7 + b * 3 + a * b + j) % 5];
            g.fill(cell);
          }
      }
      g.globalAlpha = 1;
    });
  const calls = layers.filter((l) => l.order >= 0).length;
  if (playing && calls > 1)
    for (let i = 0; i < 16; i++) {
      const v = (clock + i * 0.037) % (calls - 1),
        j = Math.floor(v),
        r = geo[j].r + (geo[j + 1].r - geo[j].r) * (v - j),
        p = point(
          (v - center) * step,
          Math.sin(i * 5) * r * 0.64,
          Math.cos(i * 4) * r * 0.5,
        );
      ball(p, 6, "#73ffe338");
      ball(p, 2.2, dark ? "#d9fff6" : "#008367");
    }
  if (labels !== "Off" && !focusLayer) {
    const grouped =
      labels === "Groups" || (labels === "Adaptive" && zoom < 1.3);
    const close = labels === "Adaptive" && zoom >= 2;
    const buckets = new Map<string, typeof tags>();
    for (const tag of tags) {
      const [p, j] = tag;
      if (p[0] < 0 || p[0] > w || p[1] < 0 || p[1] > h) continue;
      const key = grouped && groups[j] ? groups[j] : "#" + j;
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key)!.push(tag);
    }
    const cards: {
      p: number[];
      j: number;
      title: string;
      sub: string;
      key?: string;
      priority: number;
    }[] = [];
    for (const [key, list] of buckets) {
      const multi = list.length > 1;
      const open = multi && expanded === key;
      if (multi) {
        const [p, j] = list[Math.floor(list.length / 2)];
        cards.push({
          p,
          j,
          title: key + "  " + (open ? "−" : "+"),
          sub: "",
          key,
          priority: open ? 5 : 2,
        });
        if (!open) continue;
      }
      for (const [p, j] of list) {
        const l = layers[j],
          dims = l.out[0]?.shape.join(" × ") || "Unrecorded";
        cards.push({
          p,
          j,
          title:
            grouped && !open
              ? l.label
              : labels === "Tensor shapes"
                ? dims
                : close
                  ? l.label
                  : l.n.class,
          sub: close ? l.n.class + " · " + dims : open ? l.label : "",
          priority: open ? 4 : j === sel ? 3 : 1,
        });
      }
    }
    const used: number[][] = [];
    g.textAlign = "center";
    for (const { p, j, title, sub, key } of cards.sort(
      (a, b) => b.priority - a.priority,
    )) {
      g.font = "600 12px system-ui";
      const len = Math.min(
        w - 8,
        205,
        Math.max(g.measureText(title).width, sub.length * 6.4) + 28,
      );
      const x = Math.max(len / 2 + 4, Math.min(w - len / 2 - 4, p[0]));
      const height = sub ? 42 : 28;
      const sign = p[1] <= h / 2 ? -1 : 1;
      for (const side of [sign, -sign, sign * 2, -sign * 2]) {
        const y = Math.max(
          height / 2 + 3,
          Math.min(
            h - height / 2 - 3,
            p[1] +
              Math.sign(side) *
                (geo[j].r * sc + 34 + (Math.abs(side) - 1) * 49),
          ),
        );
        if (
          used.some(
            ([u, v, a, b]) =>
              Math.abs(x - u) < (len + a) / 2 + 6 &&
              Math.abs(y - v) < (height + b) / 2 + 5,
          )
        )
          continue;
        used.push([x, y, len, height]);
        const accent = colors[j],
          active = key ? key === expanded : j === sel || j === hovered;
        line(p, [x, y], dark ? "#a3d6d6ac" : "#487775a6", 1.2);
        ball(p, 3, accent);
        const q = new Path2D();
        q.roundRect(x - len / 2, y - height / 2, len, height, 8);
        g.fillStyle = active ? "#126c62" : dark ? "#192b3b" : "#ffffff";
        g.fill(q);
        g.strokeStyle = accent;
        g.lineWidth = 1;
        g.stroke(q);
        g.fillStyle = active || dark ? "#f4ffff" : "#193949";
        g.fillText(title, x, y + (sub ? -3 : 4), len - 14);
        if (sub) {
          g.font = "11px monospace";
          g.fillText(sub, x, y + 12, len - 12);
        }
        hits.push([q, j, key]);
        break;
      }
    }
  }
  return hits;
}
