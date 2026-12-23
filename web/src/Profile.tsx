import { useRef, useState } from "react";
import type { Profiles } from "./generated/result";
import "./profile.css";

function num(v: number | null) {
  return v == null ? "—" : Number(v.toPrecision(4)).toString();
}
function bytes(n: number) {
  return n < 1024
    ? n + " B"
    : n < 1048576
      ? num(n / 1024) + " KiB"
      : num(n / 1048576) + " MiB";
}
export function Profile({
  data,
  locate,
}: {
  data: Profiles;
  locate: (p: string) => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [index, select] = useState(data.length - 1),
    [query, search] = useState(""),
    [flags, filter] = useState(false);
  const current = data[index] ?? data[data.length - 1];
  const max = Math.max(1e-10, ...data.map((b) => Math.abs(b.loss ?? 0)));
  const rows = current.rows.filter(
    (r) =>
      (!flags ||
        r.notes.length ||
        current.findings.some((f) => f.module_path === r.path)) &&
      (r.path + " " + r.kind + " " + r.notes.join(" "))
        .toLowerCase()
        .includes(query.toLowerCase()),
  );
  function go(path: string) {
    ref.current?.close();
    locate(path);
  }
  return (
    <>
      <button className="profBtn" onClick={() => ref.current?.showModal()}>
        Training profile · {data.length}
      </button>
      <dialog className="dx prof" ref={ref} aria-label="Training profile">
        <div className="dxTop">
          <strong>Training profile</strong>
          <small>Isolated run</small>
          <button onClick={() => ref.current?.close()}>Close</button>
        </div>
        <section>
          <div className="profLoss">
            {data.map((b, i) => (
              <button
                key={i}
                aria-pressed={current === b}
                onClick={() => select(i)}
              >
                Batch {i + 1}
                <strong>Loss {num(b.loss)}</strong>
                <i
                  style={{ width: (Math.abs(b.loss ?? 0) / max) * 100 + "%" }}
                />
              </button>
            ))}
          </div>
          {current.findings.map((f, i) => (
            <p key={i}>
              <b>{f.stage}</b> · {f.message}{" "}
              {f.module_path != null && (
                <button onClick={() => go(f.module_path!)}>Locate</button>
              )}
            </p>
          ))}
          <div className="profFilter">
            <input
              type="search"
              placeholder="Filter layers or signals"
              aria-label="Filter layers or signals"
              value={query}
              onChange={(e) => search(e.target.value)}
            />
            <label>
              <input
                type="checkbox"
                checked={flags}
                onChange={(e) => filter(e.target.checked)}
              />{" "}
              Signals only
            </label>
            <small>{rows.length} layers</small>
          </div>
          <div className="profScroll">
            <table>
              <thead>
                <tr>
                  {[
                    "Module",
                    "Calls",
                    "Grad L2",
                    "Δ weight",
                    "Activations",
                    "Mean",
                    "Std",
                    "Zeros",
                    "Time ms",
                    "Output",
                    "Weights",
                    "Signals",
                  ].map((t) => (
                    <th key={t}>{t}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.path}>
                    <td>
                      <button onClick={() => go(r.path)}>
                        {r.path || "root"}
                        <small>{r.kind}</small>
                      </button>
                    </td>
                    <td>{r.calls}</td>
                    <td>{num(r.grad)}</td>
                    <td>{num(r.update)}</td>
                    <td>
                      {r.bins.length ? (
                        <div
                          className="profBins"
                          role="img"
                          aria-label={"Activation counts " + r.bins.join(", ")}
                        >
                          {r.bins.map((n, i) => (
                            <i
                              key={i}
                              title={
                                [
                                  "≤ −3",
                                  "−3 to −1",
                                  "−1 to −0.1",
                                  "−0.1 to 0",
                                  "0 to 0.1",
                                  "0.1 to 1",
                                  "1 to 3",
                                  "> 3",
                                ][i] +
                                " · " +
                                n
                              }
                              style={{
                                height: Math.max(
                                  n ? 2 : 0,
                                  (24 * n) / Math.max(...r.bins),
                                ),
                              }}
                            />
                          ))}
                        </div>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td>{num(r.mean)}</td>
                    <td>{num(r.std)}</td>
                    <td>{r.zeros == null ? "—" : num(100 * r.zeros) + "%"}</td>
                    <td>{num(r.ms)}</td>
                    <td>{bytes(r.output_bytes)}</td>
                    <td>{bytes(r.weight_bytes)}</td>
                    <td>
                      {r.notes.map((n) => (
                        <span key={n}>{n}</span>
                      ))}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p>
            Choose a layer to locate it in the final trace. Missing measurements
            appear as —. Signals describe this batch and can be intentional.
          </p>
          <small>
            Gradients and updates use L2 norms of direct parameters. Leaf
            activations use up to 4,096 samples per output tensor. Time includes
            children and instrumentation. GPU calls can be asynchronous. Bytes
            describe logical tensors and shared storage can be counted twice.
          </small>
        </section>
      </dialog>
    </>
  );
}
