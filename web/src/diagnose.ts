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
      "Check this line and the preceding statement.",
      [],
      "Python source",
    );
  if (/^(ModuleNotFoundError|ImportError)$/.test(e.type))
    return issue(
      "Import failed",
      "Verify the module name and the Python environment used by the server.",
      [["Import", message.match(/'([^']+)'/)?.[1] ?? e.type]],
      "Environment",
    );
  if (/timeout/i.test(e.type))
    return issue(
      "Inspection timed out",
      "Check the run duration and configured timeout.",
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
      "Check operation support on the current backend before changing the model.",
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
      "Review batch size and available device memory.",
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
      "The final input dimension must equal in_features. Verify the upstream width and the intended classifier width before changing either.",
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
      "Check channel order and the layer’s input channel count.",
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
      "Check the two inner dimensions and transpose order.",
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
      "Check the element count and any inferred dimension.",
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
      "Compare input, buffer and parameter placement.",
      [
        ...new Set(message.match(/\b(?:cpu|cuda|mps|meta|xpu)(?::\d+)?\b/gi)),
      ].map((d) => ["Reported device", d]),
    );
  if (/dtype|scalar type|type .*weight type/i.test(message))
    return issue(
      "Data types",
      "Check input and weight types before casting.",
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
    "Review the original exception and the recorded calls.",
    [],
    "Origin unconfirmed",
  );
}
