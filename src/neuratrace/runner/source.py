import inspect
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from torch import nn

from neuratrace.schema import Source

from .errors import location


@contextmanager
def capture(filename: str | None):
    creation: dict[int, tuple[str, int]] = {}
    original = nn.Module.__init__

    def initialize(module, *args, **kwargs):
        original(module, *args, **kwargs)
        if filename:
            pos = location(filename)
        else:
            frame = sys._getframe(1)
            pos = None
            while frame:
                if frame.f_globals.get("__name__", "").startswith(
                    "transformers.models."
                ):
                    pos = (frame.f_code.co_filename, frame.f_lineno)
                    break
                frame = frame.f_back
        if pos:
            creation[id(module)] = pos

    with patch.object(nn.Module, "__init__", initialize):
        yield creation


def source_of(module, creation):
    pos = creation.get(id(module))
    if not pos:
        try:
            cls = type(module)
            pos = inspect.getfile(cls), inspect.getsourcelines(cls)[1]
        except (TypeError, OSError):
            return None
    return Source(file=str(Path(pos[0]).resolve()), line=pos[1])
