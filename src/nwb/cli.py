import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from . import __version__
from .schema import LoaderError, Node, Result


def inspect_model(kind: str, target: str, timeout: float, **options: object) -> Result:
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "result.json"
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "nwb.runner.main",
                    kind,
                    target,
                    str(out),
                    json.dumps(options),
                ],
                timeout=timeout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                check=True,
            )
            return Result.model_validate_json(out.read_bytes())
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            message = (
                f"Inspection exceeded {timeout:g} seconds"
                if isinstance(exc, subprocess.TimeoutExpired)
                else str(exc)
            )
            return Result(
                status="error",
                error=LoaderError(type=type(exc).__name__, message=message),
            )


def display(node: Node, indent: str = "", repeat: str = "") -> None:
    def describe(ts):
        return ", ".join(f"{t.dtype}{t.shape}" for t in ts) or "–"

    shapes = (
        f"  {describe(node.in_shapes)} → {describe(node.out_shapes)}"
        if node.call_count
        else ""
    )
    if node.call_count > 1:
        shapes += f" ({node.call_count} calls)"
    print(
        f"{indent}{node.id or '<root>'} {node.class_name}{repeat}  {node.param_count:,}{shapes}"
    )
    groups = {g.first_index: g for g in node.groups}
    i = 0
    while i < len(node.children):
        group = groups.get(i)
        display(node.children[i], indent + "  ", f" x {group.count}" if group else "")
        i += group.count if group else 1


def main() -> None:
    parser = argparse.ArgumentParser(prog="nwb")
    parser.add_argument("--version", action="version", version=f"nwb {__version__}")
    cmd = parser.add_subparsers(required=True).add_parser(
        "inspect",
        description="Inspect trusted Python factories or config-only HF models.",
    )
    source = cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("target", nargs="?")
    source.add_argument("--hf")
    cmd.add_argument("--json", action="store_true")
    cmd.add_argument("--timeout", type=float, default=60)
    cmd.add_argument(
        "--forward",
        action="store_true",
        help="Trace EXAMPLE_INPUT or default HF tokens",
    )
    cmd.add_argument(
        "--input",
        action="append",
        help="Named tensor, e.g. x:float32[2,3]. Repeat for multiple inputs.",
    )
    cmd.add_argument(
        "--warn-broadcast",
        action="store_true",
        help="Trace and warn about vector/column broadcasts",
    )
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Specify a positive finite timeout")
    result = inspect_model(
        "hf" if args.hf else "file",
        args.hf or args.target,
        args.timeout,
        forward=bool(args.forward or args.input or args.warn_broadcast),
        inputs=args.input,
        watch=args.warn_broadcast,
    )
    if args.json:
        print(result.model_dump_json(by_alias=True))
    elif result.error:
        e = result.error
        if e.module_path is not None:
            print(f"Failed module: {e.module_path or '<root>'}", file=sys.stderr)
        print(
            f"{e.file or args.hf or args.target}:{e.line or '?'} {e.type}: {e.message}",
            file=sys.stderr,
        )
        if e.hint:
            print(e.hint, file=sys.stderr)
    elif result.root:
        display(result.root)
        for warning in result.warnings:
            print(
                f"{warning.get('file', '')}:{warning.get('line', '')} {warning['message']}"
                if "file" in warning
                else warning["message"],
                file=sys.stderr,
            )
    if result.status == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
