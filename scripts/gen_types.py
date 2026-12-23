"""Derive the viewer's runtime schema and TS types from complete serialized results."""

import json
import shutil
import subprocess
from pathlib import Path

from neuratrace.schema import Result

web = Path(__file__).resolve().parents[1] / "web"
out = web / "src/generated"
out.mkdir(exist_ok=True)
schema = Result.model_json_schema(mode="serialization")
# Earlier 0.2 snapshots omit source or checks. Keep all other serialized defaults required.
for model in [schema, *schema["$defs"].values()]:
    model["required"] = [k for k in model["properties"] if k not in {"source", "checks", "profiles"}]
    model["additionalProperties"] = False
(out / "result.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf8")
subprocess.run(
    [
        shutil.which("node") or "node",
        "--input-type=module",
        "-e",
        """
import {compileFromFile} from 'json-schema-to-typescript';
import {writeFileSync} from 'node:fs';
writeFileSync('src/generated/result.ts',await compileFromFile('src/generated/result.json'));
""",
    ],
    cwd=web,
    check=True,
)
