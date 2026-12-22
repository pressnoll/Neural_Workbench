import sys
from pathlib import Path
from types import FrameType

from torch import nn

from neuratrace.schema import LoaderError, Node

Location = tuple[str, int]


def user_frame(frame: FrameType, filename: str | None) -> bool:
    path = frame.f_code.co_filename
    if path.startswith("<") or "site-packages" in path or "dist-packages" in path:
        return False
    resolved = Path(path).resolve()
    if resolved.is_relative_to(Path(__file__).resolve().parent.parent):
        return False
    return (
        resolved.is_relative_to(Path(filename).parent)
        if filename
        else not resolved.is_relative_to(sys.base_prefix)
    )


def location(filename: str | None) -> Location | None:
    frame: FrameType | None = sys._getframe(1)
    while frame:
        if user_frame(frame, filename):
            return frame.f_code.co_filename, frame.f_lineno
        frame = frame.f_back
    return None


def diagnose(
    exc: Exception,
    model: nn.Module,
    node: Node,
    filename: str | None,
    fallback: Location | None,
) -> LoaderError:
    tb = exc.__traceback__
    while tb:
        if user_frame(tb.tb_frame, filename):
            fallback = (tb.tb_frame.f_code.co_filename, tb.tb_lineno)
        tb = tb.tb_next
    file, line = fallback or (filename, None)
    message = str(exc)
    hint = None
    if any(
        x in message.lower()
        for x in ("nonzero", "data-dependent", "tensor.item()", "_local_scalar_dense")
    ):
        message = (
            "A value-dependent operation cannot run on the meta device. " + message
        )
        hint = "Use an input-independent shape or inspect structure without a forward pass."
    elif isinstance(model, nn.Linear) and node.calls:
        inputs = node.calls[-1].in_shapes
        if inputs and inputs[0].shape and inputs[0].shape[-1] != model.in_features:
            message = f"Linear expected {model.in_features} features but received {inputs[0].shape[-1]} (input {inputs[0].shape})."
            hint = "Check the preceding output width and this layer’s in_features."
    return LoaderError(
        type=type(exc).__name__,
        message=message,
        file=file,
        line=line,
        module_path=node.id,
        hint=hint,
    )
