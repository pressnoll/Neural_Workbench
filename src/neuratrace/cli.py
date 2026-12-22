import argparse
import math
import subprocess
import sys
from pathlib import Path

from . import __version__
from .schema import LoaderError, Node, Result


def inspect_model(
    kind: str,
    target: str,
    timeout: float,
    *,
    forward: bool = False,
    inputs: list[str] | None = None,
    watch: bool = False,
) -> Result:
    cmd = [
        sys.executable,
        "-m",
        "neuratrace.runner.main",
        "--timeout",
        str(timeout),
        "--mode",
        "forward" if forward else "structure",
    ]
    if kind == "hf":
        cmd.extend(["--hf", target])
    else:
        filename, sep, name = target.rpartition(":")
        if not sep or not filename or not name:
            return Result(
                status="error",
                error=LoaderError(
                    type="ValueError", message="Expected file.py:factory"
                ),
            )
        cmd.extend(["--file", filename, "--factory", name])
    for spec in inputs or []:
        cmd.extend(["--input", spec])
    if watch:
        cmd.append("--warn-broadcast")
    try:
        proc = subprocess.run(
            cmd,
            timeout=timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            check=True,
        )
        return Result.model_validate_json(proc.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        message = (
            f"Inspection exceeded {timeout:g} seconds"
            if isinstance(exc, subprocess.TimeoutExpired)
            else str(exc)
        )
        return Result(
            status="error", error=LoaderError(type=type(exc).__name__, message=message)
        )


def serve(args, parser):
    import webbrowser
    from threading import Timer

    import uvicorn

    from .server.app import DIST, create_app
    from .server.watcher import Session

    filename, sep, name = args.target.rpartition(":")
    if not sep or not name or not Path(filename).is_file():
        parser.error("Expected an existing trusted file.py:factory")
    if not 1 <= args.port <= 65535:
        parser.error("Specify a port from 1 to 65535")
    if not (DIST / "index.html").is_file():
        parser.error("Build the UI first with pnpm -C web build")
    if not args.editor_url.startswith(
        (
            "vscode://",
            "vscode-insiders://",
            "cursor://",
            "pycharm://",
            "idea://",
            "zed://",
        )
    ) or not all(k in args.editor_url for k in ("{path}", "{line}")):
        parser.error("Choose a supported editor URL with {path} and {line}")
    session = Session(
        Path(filename),
        name,
        args.input or [],
        args.timeout,
        args.warn_broadcast,
        args.editor_url,
    )
    if args.open:
        Timer(0.6, webbrowser.open, args=[f"http://127.0.0.1:{args.port}/"]).start()
    uvicorn.run(
        create_app(session, args.port),
        host="127.0.0.1",
        port=args.port,
        proxy_headers=False,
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
    parser = argparse.ArgumentParser(prog="neuratrace")
    parser.add_argument("--version", action="version", version=f"neuratrace {__version__}")
    commands = parser.add_subparsers(required=True, dest="command")
    live = commands.add_parser("serve", help="Watch a trusted local Python model")
    live.add_argument("target")
    live.add_argument("--port", type=int, default=8765)
    live.add_argument("--timeout", type=float, default=60)
    live.add_argument("--input", action="append")
    live.add_argument("--warn-broadcast", action="store_true")
    live.add_argument("--open", action="store_true")
    live.add_argument("--editor-url", default="vscode://file/{path}:{line}")
    cmd = commands.add_parser(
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
    if args.command == "serve":
        serve(args, parser)
        return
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
