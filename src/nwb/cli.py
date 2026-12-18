import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from . import __version__
from .schema import LoaderError, Node, Result


def inspect_model(kind: str, target: str, timeout: float) -> Result:
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "result.json"
        try:
            subprocess.run(
                [sys.executable, "-m", "nwb.runner.main", kind, target, str(out)],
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
    print(
        f"{indent}{node.id or '<root>'} {node.class_name}{repeat}  {node.param_count:,}"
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
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Specify a positive finite timeout")
    result = inspect_model(
        "hf" if args.hf else "file", args.hf or args.target, args.timeout
    )
    if args.json:
        print(result.model_dump_json(by_alias=True))
    elif result.error:
        e = result.error
        print(
            f"{e.file or args.hf or args.target}:{e.line or '?'} {e.type}: {e.message}",
            file=sys.stderr,
        )
        if e.hint:
            print(e.hint, file=sys.stderr)
    elif result.root:
        display(result.root)
        for warning in result.warnings:
            print(warning["message"], file=sys.stderr)
    if result.status == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
