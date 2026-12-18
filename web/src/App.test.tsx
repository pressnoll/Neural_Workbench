import { expect, test } from "vitest";
import { example, samples, type Sample } from "./data";
import { start, reduce, visible, readResult, all } from "./state/store";
for (const key of Object.keys(samples) as Sample[])
  test("validates " + key, async () => {
    const result = await example(key);
    expect(result.root?.id).toBe("");
    expect(result.status).toBe(key === "bug_shape" ? "error" : "ok");
  });
test("reject incompatible input", () =>
  expect(() => readResult({ status: "ok" })).toThrow());
test("unfold groups and collapse descendants", async () => {
  let s = start(await example("mini_gpt"));
  expect(visible(s).find((r) => r.group)?.group?.count).toBe(4);
  s = reduce(s, { type: "toggle", id: ":blocks.0" });
  expect(visible(s).filter((r) => r.parent.id === "blocks")).toHaveLength(4);
  s = reduce(s, { type: "toggle", id: "blocks.1" });
  expect(visible(s).some((r) => r.node.id === "blocks.1.ff")).toBe(true);
  s = reduce(s, { type: "toggle", id: "blocks.1" });
  expect(visible(s).some((r) => r.node.id === "blocks.1.ff")).toBe(false);
  expect(visible(reduce(s, { type: "expand" }))).toHaveLength(
    all(s.result.root!).length - 1,
  );
  expect(visible(reduce(s, { type: "collapse" }))).toHaveLength(5);
});
test("search opens every matching path", async () => {
  const s = reduce(start(await example("mini_gpt")), {
    type: "search",
    id: "GELU",
  });
  expect(visible(s).filter((r) => r.node.class === "GELU")).toHaveLength(4);
});
test("reveal failure on load and inside a rolled group", async () => {
  const broken = await example("bug_shape");
  expect(start(broken).selected).toBe("1");
  const deep = await example("mini_gpt");
  const s = start({
    ...deep,
    status: "error",
    error: { ...broken.error!, module_path: "blocks.3.ff.2" },
  });
  expect(visible(s).some((r) => r.node.id === s.selected)).toBe(true);
});
import { editorLink } from "./live";
test("editor paths", () => {
  const template = "vscode://file/{path}:{line}";
  expect(editorLink("/tmp/one two/a#b.py", 3, template)).toBe(
    "vscode://file/tmp/one%20two/a%23b.py:3",
  );
  expect(editorLink("C:\\Users\\Test Name\\net.py", 9, template)).toBe(
    "vscode://file/C:/Users/Test%20Name/net.py:9",
  );
  expect(
    editorLink("/tmp/model.py", 5, "pycharm://open?file={path}&line={line}"),
  ).toBe("pycharm://open?file=/tmp/model.py&line=5");
});

test("a reload keeps the selected layer, open groups and search", async () => {
  const first = await example("mini_gpt");
  let state = reduce(start(first), { type: "search", id: "qkv" });
  state = reduce(state, { type: "select", id: "blocks.2.qkv" });
  const next = reduce(state, { type: "load", result: structuredClone(first) });
  expect(next.selected).toBe("blocks.2.qkv");
  expect(next.query).toBe("qkv");
  expect(visible(next).some((r) => r.node.id === next.selected)).toBe(true);
  const removed = reduce(next, { type: "load", result: await example("mlp") });
  expect(removed.selected).toBe("");
});
