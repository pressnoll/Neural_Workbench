import { editorLink } from "../live";
import type { Node, Result, TensorInfo } from "../generated/result";
import { count, shape } from "./Card";
function Tensors({ items, label }: { items: TensorInfo[]; label: string }) {
  return (
    <div className="tensor">
      <small>{label}</small>
      {items.length
        ? items.map((v, i) => (
            <div key={i}>
              <code>{shape([v])}</code> <small>{v.dtype}</small>
            </div>
          ))
        : "—"}
    </div>
  );
}
export function Inspector({
  node: n,
  result,
  editor,
}: {
  node: Node;
  result: Result;
  editor?: string;
}) {
  const findings =
    result.checks?.filter(
      (c) =>
        c.module_path === n.id &&
        (c.status === "error" || c.status === "warning"),
    ) ?? [];
  const total = result.root!.param_count;
  return (
    <aside aria-label="Inspector">
      <h3>Inspector</h3>
      <h2>{n.class}</h2>
      <code>{n.id || "Model root"}</code>
      {editor && n.source && (
        <a
          className="source"
          title={n.source.file}
          href={editorLink(n.source.file, n.source.line, editor)}
        >
          {n.source.file.split(/[\\/]/).pop()}:{n.source.line} ↗
        </a>
      )}
      {n.extra_repr && <p>{n.extra_repr}</p>}
      {findings.length > 0 && (
        <section className="layerIssues">
          <h3>What happened here</h3>
          {findings.map((finding, i) => (
            <p key={i}>
              <strong>{finding.stage}</strong> · {finding.message}
            </p>
          ))}
        </section>
      )}
      {result.warnings.map((w, i) => (
        <p key={i} className="warn">
          {w.message}
          <br />
          {w.file && w.file + ":" + w.line}
        </p>
      ))}
      <h3>Tensor shapes</h3>
      {!n.call_count ? (
        <p>{result.root?.call_count ? "No call recorded" : "Structure only"}</p>
      ) : (
        n.calls.map((c, i) => (
          <section key={i}>
            <small>
              {n.call_count > 1 ? "Call " + (i + 1) + " · " : ""}Execution #
              {c.exec_index + 1}
              {!c.completed ? " · incomplete" : ""}
            </small>
            <Tensors items={c.in_shapes} label="Input" />
            <Tensors items={c.out_shapes} label="Output" />
          </section>
        ))
      )}
      <h3>Parameters</h3>
      <b>{count(n.param_count)}</b> <small>including children</small>
      {total > 0 && (
        <>
          <div className="bar">
            <div style={{ width: (100 * n.param_count) / total + "%" }} />
          </div>
          <small>
            {((100 * n.param_count) / total).toFixed(2)}% of model total
          </small>
        </>
      )}
      {n.own_params.length > 0 && (
        <>
          <h3>Own parameters</h3>
          <table>
            <thead>
              <tr>
                <th>Name</th>
                <th>Shape</th>
                <th>Type</th>
              </tr>
            </thead>
            <tbody>
              {n.own_params.map((p) => (
                <tr key={p.name}>
                  <td>{p.name}</td>
                  <td>{p.shape.join(" × ") || "scalar"}</td>
                  <td>{p.dtype}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </aside>
  );
}
