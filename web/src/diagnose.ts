import type { LoaderError } from "./generated/result";
export function diagnose(e: LoaderError) {
  const message = e.message,
    raw = e.type + " " + message;
  function issue(
    title: string,
    check: string,
    rows: string[][] = [],
    origin = "Execution",
    summary = message.split("\n")[0],
  ) {
    return { title, check, rows, origin, summary };
  }
  if (/^(SyntaxError|IndentationError|TabError)$/.test(e.type))
    return issue(
      e.type,
      "Python could not parse the file, so model execution never began.",
      [],
      "Python source",
    );
  if (/^(ModuleNotFoundError|ImportError)$/.test(e.type))
    return issue(
      "Import failed",
      "Python could not load a dependency in the environment running the inspection.",
      [["Import", message.match(/'([^']+)'/)?.[1] ?? e.type]],
      "Environment",
    );
  if (/timeout/i.test(e.type))
    return issue(
      "Inspection timed out",
      "The inspection exceeded its time limit before it could finish.",
      [],
      "Inspector",
    );
  if (
    /NotImplementedError|unsupported|no fake impl|meta tensor|not supported on meta/i.test(
      raw,
    )
  )
    return issue(
      "Operation unavailable",
      "The inspection backend could not execute this operation. It may still work on another backend.",
      [["Operation or limitation", message.split("\n")[0]]],
      "Backend or inspection limitation possible",
    );
  if (
    /out of memory|OutOfMemoryError|MemoryError|can't allocate memory/i.test(
      raw,
    )
  )
    return issue(
      "Memory allocation failed",
      "The operation requested more memory than the runtime could allocate.",
      message
        .split(/[\n.]\s+/)
        .filter((s) => /\d\s*[KMGT]?i?B/i.test(s))
        .map((s) => ["Reported memory", s]),
      "Resources",
    );
  let m = message.match(
    /Linear expected (\d+) features but received (\d+)(?: \(input (\[[\d, ]+\]))?/i,
  );
  if (m)
    return issue(
      "Input dimension mismatch",
      "Each input row needs one feature per column in the layer’s weight matrix. The incoming row has a different width.",
      [
        ["Received", m[2]],
        ["Expected", m[1]],
        ...(m[3] ? [["Input", m[3]]] : []),
      ],
      "Execution",
      "Received " + m[2] + " features, expected " + m[1],
    );
  m = message.match(/expected .*?(\d+) channels.*?(?:got|received) (\d+)/i);
  if (m)
    return issue(
      "Channel mismatch",
      "The input has a different number of channels from the number this layer was built to process.",
      [
        ["Received channels", m[2]],
        ["Expected channels", m[1]],
      ],
    );
  m = message.match(
    /mat1 and mat2 shapes cannot be multiplied \((\d+)x(\d+) and (\d+)x(\d+)\)/i,
  );
  if (m)
    return issue(
      "Matrix dimensions",
      "Matrix multiplication pairs each column of the left matrix with a row of the right matrix. The two counts differ.",
      [
        ["Left", m[1] + " × " + m[2]],
        ["Right", m[3] + " × " + m[4]],
        ["Inner dimensions", m[2] + " vs " + m[3]],
      ],
    );
  m = message.match(
    /shape '?(\[[\d, \-]+\])'? is invalid for input of size (\d+)/i,
  );
  if (m) {
    const dims = m[1].slice(1, -1).split(",").map(Number);
    return issue(
      "Invalid reshape",
      "Reshaping must preserve the number of elements. The requested dimensions cannot represent this input.",
      [
        ["Input elements", m[2]],
        ["Target shape", m[1]],
        [
          "Target elements",
          dims.includes(-1)
            ? "Inferred dimension"
            : String(dims.reduce((a, b) => a * b, 1)),
        ],
      ],
    );
  }
  if (/same device|device mismatch|expected .*device/i.test(message))
    return issue(
      "Device placement",
      "The operation requires tensors on a compatible device. Their current device placement conflicts.",
      [
        ...new Set(message.match(/\b(?:cpu|cuda|mps|meta|xpu)(?::\d+)?\b/gi)),
      ].map((d) => ["Reported device", d]),
    );
  if (/dtype|scalar type|type .*weight type/i.test(message))
    return issue(
      "Data types",
      "The operation received incompatible numeric types for its inputs or weights.",
      [
        ...new Set(
          message.match(
            /\b(?:torch\.)?(?:float|double|long|half|int|bfloat|bool)\d*\b/gi,
          ),
        ),
      ].map((d) => ["Reported type", d]),
    );
  return issue(
    e.type,
    "The inspection stopped here. The recorded calls identify where it stopped, but the exception alone does not establish the cause.",
    [],
    "Origin unconfirmed",
  );
}

export function inputMismatch(type: string, config: string, actual?: number[]) {
  if (!actual?.length) return;
  const conv = type.match(/^Conv(?:Transpose)?([123])d$/);
  const linear = type === "Linear";
  if (!linear && !conv) return;
  const rank = conv ? Number(conv[1]) : 0;
  if (conv && actual.length !== rank + 1 && actual.length !== rank + 2) return;
  const axis = linear ? actual.length - 1 : actual.length - rank - 1;
  const value = linear
    ? config.match(/in_features=(\d+)/)
    : config.match(/^\s*(\d+),/);
  if (!value) return;
  const expected = actual.slice();
  expected[axis] = Number(value[1]);
  const delta = actual[axis] - expected[axis];
  if (!delta) return;
  return {
    actual,
    expected,
    delta,
    axis,
    unit: linear ? "feature" : "channel",
  };
}
