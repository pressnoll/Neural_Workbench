import ast
import inspect
import sys
import textwrap
import traceback
from pathlib import Path

from nwb.schema import LoaderError, Result


def run(kind: str, target: str) -> Result:
    filename = (
        str(Path(target.rpartition(":")[0]).resolve()) if kind == "file" else None
    )
    files = [filename] if filename else []
    try:
        from . import hf, loader
        from .rolling import roll
        from .tree import tree

        model = loader.load(target) if filename else hf.load(target)
        root = tree(model)
        roll(root)
        result = Result(root=root, loaded_files=files)
        if filename:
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


if __name__ == "__main__":
    _, kind, target, out = sys.argv
    Path(out).write_text(
        run(kind, target).model_dump_json(by_alias=True), encoding="utf8"
    )
