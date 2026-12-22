import { useEffect, useRef, useState } from "react";
import { ScanLine } from "lucide-react";
import "@fontsource-variable/manrope";
import "./scanner.css";

type Scene = ReturnType<typeof import("./scanner.js").mountScanner>;

function Fallback() {
  return (
    <svg
      className="fallback"
      viewBox="0 0 320 140"
      fill="none"
      aria-hidden="true"
    >
      {[0, 1, 2, 3, 4, 5, 6].map((i) => (
        <g
          key={i}
          transform={`translate(${40 + i * 40} ${84 - i * 5}) skewY(18)`}
        >
          <rect
            x="-16"
            y="-44"
            width="32"
            height="80"
            rx="4"
            fill="currentColor"
            fillOpacity=".09"
            stroke="currentColor"
            strokeOpacity=".55"
          />
          {[-25, -7, 11, 29].map((y) => (
            <circle key={y} cy={y} r="3" fill="currentColor" />
          ))}
        </g>
      ))}
      <path
        className="beam"
        d="M140 8l40 13v110l-40-13z"
        fill="#00daca"
        fillOpacity=".36"
        stroke="#08bfc3"
      />
    </svg>
  );
}
export function FirstInspection({
  opening = false,
  name,
  dark,
}: {
  opening?: boolean;
  name: string;
  dark: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const scene = useRef<Scene | null>(null);
  const theme = useRef(dark);
  const [ready, setReady] = useState(false);
  useEffect(() => {
    theme.current = dark;
    scene.current?.setDark(dark);
  }, [dark]);
  useEffect(() => {
    const canvas = ref.current!;
    let cancelled = false;
    function stop() {
      cancelled = true;
      scene.current?.dispose();
      scene.current = null;
    }
    function lost() {
      stop();
      setReady(false);
    }
    canvas.addEventListener("webglcontextlost", lost);
    // Load the 3D engine only for a live first run. Fast results can unmount
    // this view before the module resolves.
    void import("./scanner.js")
      .then(({ mountScanner }) => {
        if (cancelled) return;
        scene.current = mountScanner(canvas, theme.current);
        setReady(true);
      })
      .catch(() => {
        if (!cancelled) lost();
      });
    return () => {
      canvas.removeEventListener("webglcontextlost", lost);
      stop();
    };
  }, []);
  const split = name.lastIndexOf(".");
  return (
    <div className="scanView">
      <svg
        className="waves"
        viewBox="0 0 1440 800"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        {Array.from({ length: 26 }, (_, i) => (
          <path
            key={i}
            d={`M-20 ${560 + i * 5} C210 ${735 - i * 3} 330 ${775 + i * 6} 650 ${690 + i * 5} S1160 ${525 + i * 10} 1460 ${585 + i * 6}`}
          />
        ))}
      </svg>
      <div className="label" role="status">
        <div>
          <ScanLine />
          {opening ? "Opening" : "Inspecting"}
        </div>
        <h1>
          {split > 0 ? (
            <>
              {name.slice(0, split)}
              <span>{name.slice(split)}</span>
            </>
          ) : (
            name
          )}
        </h1>
      </div>
      {!ready && <Fallback />}
      <canvas
        ref={ref}
        tabIndex={ready ? 0 : -1}
        aria-hidden={!ready}
        style={{ visibility: ready ? "visible" : "hidden" }}
        aria-label="Illustrative network scan. Drag or use arrow keys to rotate. Space pauses or resumes."
      />
    </div>
  );
}
