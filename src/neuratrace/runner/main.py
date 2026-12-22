import argparse
import ast
import inspect
import os
import sys
import textwrap
import traceback
from pathlib import Path

from neuratrace.schema import LoaderError, Result


def run(
    kind: str,
    target: str,
    forward: bool | None = False,
    inputs: list[str] | None = None,
    watch: bool = False,
) -> Result:
    filename = (
        str(Path(target.rpartition(":")[0]).resolve()) if kind == "file" else None
    )
    files = [filename] if filename else []
    try:
        from . import hf, loader
        from .rolling import roll
        from .shapes import flatten
        from .source import capture, source_of
        from .tree import tree

        with capture(filename) as locations:
            model = loader.load(target) if filename else hf.load(target)
        root = tree(model)
        by_path = dict(model.named_modules())
        for node in flatten(root):
            if node.id in by_path:
                node.source = source_of(by_path[node.id], locations)
        roll(root)
        result = Result(root=root, loaded_files=files)
        if forward is None:
            forward = bool(
                inputs or hasattr(sys.modules.get("_neuratrace_model"), "EXAMPLE_INPUT")
            )
        if forward:
            from .shapes import parse, trace

            try:
                if inputs:
                    kwargs = parse(inputs)
                elif filename:
                    example = getattr(sys.modules["_neuratrace_model"], "EXAMPLE_INPUT", None)
                    if not isinstance(example, dict):
                        raise ValueError(
                            "Define EXAMPLE_INPUT or provide --input name:dtype[dimensions]"
                        )
                    import torch
                    from torch.utils._pytree import tree_map

                    kwargs = tree_map(
                        lambda t: t.to("meta") if isinstance(t, torch.Tensor) else t,
                        example,
                    )
                else:
                    kwargs = parse(["input_ids:int64[1,128]"])
                import torch

                with torch.device("meta"):
                    trace(model, result, kwargs, watch, locations)
            except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
                result.status = "error"
                result.error = LoaderError(
                    type=type(exc).__name__,
                    message=str(exc),
                    file=filename,
                    hint="Check the model input names, shapes and dtypes.",
                )
        elif filename:
            try:
                source = textwrap.dedent(inspect.getsource(model.forward))
                if any(
                    isinstance(n, ast.Attribute) and n.attr == "nonzero"
                    for n in ast.walk(ast.parse(source))
                ):
                    result.warnings.append(
                        {
                            "kind": "dynamic",
                            "message": "forward references nonzero. Output size may depend on values. No forward pass was run.",
                        }
                    )
            except (OSError, TypeError, SyntaxError):
                pass
        return result
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - user factory boundary
        frames = traceback.extract_tb(exc.__traceback__)
        line = next(
            (f.lineno for f in reversed(frames) if f.filename == filename), None
        )
        if isinstance(exc, SyntaxError):
            filename, line = exc.filename, exc.lineno
        hint = (
            "Use a factory that constructs the architecture without loading a checkpoint or reading tensor values."
            if filename
            else "Check the config name, local files and transformers installation."
        )
        return Result(
            status="error",
            loaded_files=files,
            error=LoaderError(
                type=type(exc).__name__,
                message=str(exc),
                file=filename,
                line=line,
                hint=hint,
            ),
        )


def main():
    parser = argparse.ArgumentParser()
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--file", type=Path)
    target.add_argument("--hf")
    parser.add_argument("--factory", default="build")
    parser.add_argument("--input", action="append")
    parser.add_argument(
        "--timeout", type=float, default=60, help="Deadline enforced by the parent"
    )
    parser.add_argument("--warn-broadcast", action="store_true")
    parser.add_argument(
        "--mode", choices=["auto", "forward", "structure"], default="auto"
    )
    args = parser.parse_args()
    # Reserve stdout for the protocol, including when native code prints.
    output = os.dup(1)
    os.dup2(2, 1)
    file = args.file.resolve() if args.file else None
    if file and file.parent.is_dir():
        os.chdir(file.parent)
    mode = {"auto": None, "forward": True, "structure": False}[args.mode]

    import importlib.machinery
    from unittest.mock import patch

    before = set(sys.modules)
    sys.dont_write_bytecode = True
    # Ignore same-size bytecode cached in the same timestamp second.
    loader = importlib.machinery.SourceFileLoader
    original = loader.get_code

    def fresh(self, fullname):
        if (
            file
            and self.path.startswith(str(file.parent) + os.sep)
            and "site-packages" not in self.path
        ):
            return self.source_to_code(self.get_data(self.path), self.path)
        return original(self, fullname)

    with patch.object(loader, "get_code", fresh):
        result = run(
            "file" if file else "hf",
            f"{file}:{args.factory}" if file else args.hf,
            mode,
            args.input,
            args.warn_broadcast,
        )
    if file:
        deps = {file}
        for name in set(sys.modules) - before:
            path = getattr(sys.modules.get(name), "__file__", None)
            if isinstance(path, str) and path.endswith(".py"):
                local = Path(path).resolve()
                if (
                    local.is_relative_to(file.parent)
                    and "site-packages" not in local.parts
                ):
                    deps.add(local)
        if result.error and result.error.file:
            local = Path(result.error.file).resolve()
            if local.is_relative_to(file.parent):
                deps.add(local)
        result.loaded_files = [str(file), *sorted(str(p) for p in deps - {file})]
    with os.fdopen(output, "w", encoding="utf8") as protocol:
        print(result.model_dump_json(by_alias=True), file=protocol)


if __name__ == "__main__":
    main()
