import { useRef, useState, useLayoutEffect } from "react";
import type { Action, Row, State } from "../state/store";
import { Card } from "./Card";
const H = 74;
export function Outline({
  rows,
  state,
  send,
  focus,
  jump,
}: {
  rows: Row[];
  state: State;
  send: (a: Action) => void;
  focus: string;
  jump: number;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [top, scroll] = useState(0),
    [height, size] = useState(600),
    [active, setActive] = useState(0);
  const idx = Math.min(active, Math.max(0, rows.length - 1));
  const start = Math.max(0, Math.floor(top / H) - 1),
    end = Math.ceil((top + height) / H) + 1;
  function move(i: number) {
    const el = box.current;
    if (!el || i < 0 || i >= rows.length) return;
    setActive(i);
    if (i * H < el.scrollTop) el.scrollTop = i * H;
    if ((i + 1) * H > el.scrollTop + el.clientHeight)
      el.scrollTop = Math.max(0, (i + 1 - Math.floor(el.clientHeight / H)) * H);
    scroll(el.scrollTop);
  }
  useLayoutEffect(() => {
    const el = box.current!;
    const obs = new ResizeObserver(() => size(el.clientHeight));
    obs.observe(el);
    return () => obs.disconnect();
  }, []);
  useLayoutEffect(() => {
    const index = rows.findIndex((r) => r.node.id === focus);
    move(Math.max(0, index));
  }, [focus, state.result, state.query, jump]);
  useLayoutEffect(() => {
    scroll(box.current!.scrollTop);
  }, [rows.length]);
  return (
    <div
      tabIndex={0}
      className="outline"
      ref={box}
      role="tree"
      aria-label="Model layers"
      aria-activedescendant={
        rows[idx] && idx >= start && idx < end ? "row" + idx : undefined
      }
      onScroll={(e) => scroll(e.currentTarget.scrollTop)}
      onKeyDown={(e) => {
        if (e.target !== e.currentTarget || !rows[idx]) return;
        const { key, node, group, parent } = rows[idx];
        const toggle = () => send({ type: "toggle", id: key });
        switch (e.key) {
          case "ArrowDown":
            move(idx + 1);
            break;
          case "ArrowUp":
            move(idx - 1);
            break;
          case "Home":
            move(0);
            break;
          case "End":
            move(rows.length - 1);
            break;
          case "ArrowRight":
            if (group || node.children.length) {
              if (state.open.has(key)) move(idx + 1);
              else toggle();
            }
            break;
          case "ArrowLeft":
            if (state.open.has(key)) toggle();
            else move(rows.findIndex((r) => r.node.id === parent.id));
            break;
          case "Enter":
            send({ type: "select", id: node.id });
            break;
          default:
            return;
        }
        e.preventDefault();
      }}
    >
      {!rows.length && (
        <p className="empty">
          This module has no child layers. Select the model name to inspect its
          tensors.
        </p>
      )}
      <div style={{ height: rows.length * H, position: "relative" }}>
        {rows.slice(start, end).map((row, i) => (
          <div
            id={"row" + (start + i)}
            key={row.key}
            className={"slot " + (idx === start + i ? "current" : "")}
            style={{ top: (i + start) * H, height: H }}
            onMouseDown={() => {
              setActive(start + i);
              box.current?.focus({ preventScroll: true });
            }}
          >
            <Card row={row} state={state} send={send} />
          </div>
        ))}
      </div>
    </div>
  );
}
