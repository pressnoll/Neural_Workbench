import { useEffect, useState } from "react";
import type { Result } from "./generated/result";
const embedded = typeof document === "undefined" ? null : document.getElementById("nt-report");
export const localReport = !!embedded;
export const live = localReport ||
  typeof document !== "undefined" &&
  !!document.querySelector('meta[name="neuratrace-live"]');
export interface Snapshot {
  status: "idle" | "running" | "ok" | "error" | "timeout";
  name: string;
  editor: string;
  last_good: Result | null;
  result: Result | null;
  revision: number;
  duration_ms?: number;
}
export function useLive() {
  const [snapshot, set] = useState<Snapshot>();
  const [offline, disconnected] = useState(false);
  useEffect(() => {
    if (!live) return;
    if (embedded) {
      const report: Snapshot = JSON.parse(embedded.textContent!);
      document.title = report.name + " · NeuraTrace";
      if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        set(report);
        return;
      }
      set({ ...report, status: "running", result: null });
      const ready = window.setTimeout(() => set(report), 750);
      return () => window.clearTimeout(ready);
    }
    let socket: WebSocket,
      timer: number,
      stopped = false;
    function connect() {
      socket = new WebSocket("ws://" + window.location.host + "/ws");
      socket.onmessage = (e) => {
        set(JSON.parse(e.data));
        disconnected(false);
      };
      socket.onclose = () => {
        if (!stopped) {
          disconnected(true);
          timer = window.setTimeout(connect, 1200);
        }
      };
    }
    connect();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      socket.close();
    };
  }, []);
  return { snapshot, offline };
}

export function editorLink(file: string, line: number, template: string) {
  if (!/^(vscode|vscode-insiders|cursor|pycharm|idea|zed):\/\//.test(template))
    return undefined;
  let path = file
    .replaceAll("\\", "/")
    .split("/")
    .map((s, i) =>
      i === 0 && /^[A-Za-z]:$/.test(s) ? s : encodeURIComponent(s),
    )
    .join("/");
  if (path.startsWith("/") && template.includes("/{path}"))
    path = path.slice(1);
  return template.replaceAll("{path}", path).replaceAll("{line}", String(line));
}
