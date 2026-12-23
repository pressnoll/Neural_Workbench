import { it, expect } from "vitest";
import { diagnose, inputMismatch } from "./diagnose";
const examples = [
  ["SyntaxError", "invalid syntax", "SyntaxError"],
  ["ModuleNotFoundError", "No module named 'abc'", "Import failed"],
  [
    "RuntimeError",
    "Linear expected 100 features but received 32 (input [1, 32]).",
    "Input dimension mismatch",
  ],
  [
    "RuntimeError",
    "expected input to have 32 channels, but got 8 channels instead",
    "Channel mismatch",
  ],
  [
    "RuntimeError",
    "mat1 and mat2 shapes cannot be multiplied (1x32 and 100x4)",
    "Matrix dimensions",
  ],
  [
    "RuntimeError",
    "shape '[3, 4]' is invalid for input of size 10",
    "Invalid reshape",
  ],
  ["RuntimeError", "expected scalar type Half but found Float", "Data types"],
  [
    "RuntimeError",
    "Expected all tensors to be on the same device, cpu and cuda:0",
    "Device placement",
  ],
  [
    "RuntimeError",
    "CUDA out of memory. Tried to allocate 1 GiB",
    "Memory allocation failed",
  ],
  ["NotImplementedError", "no fake impl", "Operation unavailable"],
  ["TimeoutError", "time limit", "Inspection timed out"],
  ["OtherError", "no context", "OtherError"],
];
it.each(examples)("%s %s", (type, message, title) =>
  expect(
    diagnose({
      type,
      message,
      module_path: null,
      file: null,
      line: null,
      hint: null,
    }).title,
  ).toBe(title),
);
it("keeps ambiguous errors unassigned", () =>
  expect(
    diagnose({
      type: "RuntimeError",
      message: "unknown",
      module_path: null,
      file: null,
      line: null,
      hint: null,
    }).origin,
  ).toBe("Origin unconfirmed"));
it("compares feature and channel axes only when known", () => {
  expect(inputMismatch("Linear", "in_features=128", [4, 64])).toMatchObject({
    axis: 1,
    delta: -64,
  });
  expect(
    inputMismatch("Conv2d", "3, 8, kernel_size=(3, 3)", [2, 4, 32, 32]),
  ).toMatchObject({ axis: 1, delta: 1 });
  expect(inputMismatch("Conv2d", "3, 8", [4, 32, 32])?.axis).toBe(0);
  expect(inputMismatch("Conv2d", "3, 8", [4, 32])).toBeUndefined();
  expect(inputMismatch("Linear", "in_features=64", [4, 64])).toBeUndefined();
  expect(inputMismatch("Custom", "", [2])).toBeUndefined();
});
