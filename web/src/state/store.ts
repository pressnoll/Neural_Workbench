import Ajv from "ajv";
import schema from "../generated/result.json";
import type { Node, Result, RolledGroup } from "../generated/result";
const validate = new Ajv({ strict: false }).compile<Result>(schema);
export function readResult(value: unknown): Result {
  if (!validate(value) || value.schema_version !== "0.2")
    throw Error("Choose a complete NeuraTrace 0.2 inspection JSON file.");
  if (!value.root && !value.error)
    throw Error("This inspection has no model or error.");
  const ids = new Set<string>();
  function check(n: Node) {
    if (ids.has(n.id)) throw Error("Duplicate module path.");
    ids.add(n.id);
    let last = -1;
    for (const g of n.groups) {
      if (
        g.first_index <= last ||
        g.count < 2 ||
        g.last_index - g.first_index + 1 !== g.count ||
        n.children[g.first_index]?.id !== g.first ||
        n.children[g.last_index]?.id !== g.last ||
        g.representative !== g.first
      )
        throw Error("Invalid repeated module range.");
      last = g.last_index;
    }
    n.children.forEach(check);
  }
  if (value.root) check(value.root);
  return value;
}
export function all(n: Node): Node[] {
  return [n, ...n.children.flatMap(all)];
}
export type State = {
  result: Result;
  open: Set<string>;
  selected: string;
  query: string;
};
export type Action =
  | { type: "toggle" | "select" | "search" | "locate"; id: string }
  | { type: "collapse" | "expand" | "failure" }
  | { type: "load"; result: Result };
export const groupKey = (g: RolledGroup) => ":" + g.first;
export const match = (n: Node, q: string) =>
  !!q.trim() &&
  [n.id, n.class].some((v) => v.toLowerCase().includes(q.trim().toLowerCase()));
function reveal(root: Node, test: (n: Node) => boolean, open: Set<string>) {
  function visit(n: Node): boolean {
    let found = false;
    n.children.forEach((child, i) => {
      if (!visit(child)) return;
      found = true;
      open.add(n.id);
      for (const g of n.groups)
        if (i >= g.first_index && i <= g.last_index) open.add(groupKey(g));
    });
    return test(n) || found;
  }
  visit(root);
}
function initial(result: Result) {
  const open = new Set<string>();
  const root = result.root;
  // Expose one representative for a container made entirely of repeats.
  for (const n of root?.children ?? [])
    if (n.groups[0]?.count === n.children.length) open.add(n.id);
  const failed = result.error?.module_path;
  if (root && failed != null) reveal(root, (n) => n.id === failed, open);
  return open;
}
export function start(result: Result): State {
  return {
    result,
    open: initial(result),
    selected: result.error?.module_path ?? "",
    query: "",
  };
}
export function reduce(s: State, a: Action): State {
  if (a.type === "load") {
    if (a.result === s.result) return s;
    const next = start(a.result);
    if (!a.result.root || a.result.error) return next;
    const open = new Set(s.open);
    if (s.query) reveal(a.result.root, (n) => match(n, s.query), open);
    return {
      ...s,
      result: a.result,
      open,
      selected: all(a.result.root).some((n) => n.id === s.selected)
        ? s.selected
        : "",
    };
  }
  const root = s.result.root;
  if (!root) return s;
  if (a.type === "collapse" || a.type === "failure") return start(s.result);
  if (a.type === "select") return { ...s, selected: a.id };
  const open = new Set(s.open);
  if (a.type === "locate") {
    reveal(root, (n) => n.id === a.id, open);
    return { ...s, open, query: "", selected: a.id };
  }
  if (a.type === "search") {
    const next = initial(s.result);
    if (a.id.trim()) reveal(root, (n) => match(n, a.id), next);
    return { ...s, query: a.id, open: next };
  }
  if (a.type === "toggle") {
    if (open.has(a.id)) open.delete(a.id);
    else open.add(a.id);
  }
  if (a.type === "expand")
    for (const n of all(root)) {
      open.add(n.id);
      n.groups.forEach((g) => open.add(groupKey(g)));
    }
  return { ...s, open };
}
export type Row = {
  node: Node;
  parent: Node;
  depth: number;
  group?: RolledGroup;
  tag?: RolledGroup;
  key: string;
};
export function visible(s: State) {
  const rows: Row[] = [];
  function visit(parent: Node, depth: number) {
    const children: Row[] = [];
    parent.children.forEach((node, i) => {
      const range = parent.groups.find(
        (g) => g.first_index <= i && g.last_index >= i,
      );
      const group = range && !s.open.has(groupKey(range)) ? range : undefined;
      if (group && i !== group.first_index) return;
      children.push({
        node,
        parent,
        depth,
        group,
        tag: range?.first === node.id ? range : undefined,
        key: group ? groupKey(group) : node.id,
      });
    });
    children.sort(
      (a, b) =>
        (a.node.exec_index ?? Infinity) - (b.node.exec_index ?? Infinity),
    );
    for (const row of children) {
      rows.push(row);
      if (!row.group && s.open.has(row.node.id)) visit(row.node, depth + 1);
    }
  }
  if (s.result.root) visit(s.result.root, 0);
  return rows;
}
