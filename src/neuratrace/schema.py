from typing import Literal

from pydantic import BaseModel, Field, PrivateAttr


class Parameter(BaseModel):
    name: str
    shape: list[int]
    dtype: str


class RolledGroup(BaseModel):
    first: str
    last: str
    first_index: int
    last_index: int
    count: int
    representative: str


class TensorInfo(BaseModel):
    shape: list[int]
    dtype: str


class Call(BaseModel):
    exec_index: int
    in_shapes: list[TensorInfo]
    out_shapes: list[TensorInfo] = []
    completed: bool = False


class Source(BaseModel):
    file: str
    line: int


class Node(BaseModel):
    source: Source | None = None
    exec_index: int | None = None
    call_count: int = 0
    calls: list[Call] = []
    in_shapes: list[TensorInfo] = []
    out_shapes: list[TensorInfo] = []
    id: str
    class_name: str = Field(serialization_alias="class", validation_alias="class")
    param_count: int
    extra_repr: str
    own_params: list[Parameter]
    children: list["Node"]
    groups: list[RolledGroup] = []


class LoaderError(BaseModel):
    module_path: str | None = None
    type: str
    message: str
    file: str | None = None
    line: int | None = None
    hint: str | None = None


class Check(BaseModel):
    stage: Literal["Forward", "Loss", "Gradients", "Optimizer", "Step"]
    status: Literal["pass", "warning", "error", "skipped"]
    message: str
    module_path: str | None = None


class Measurement(BaseModel):
    path: str
    kind: str
    calls: int = 0
    ms: float = 0
    output_bytes: int = 0
    weight_bytes: int = 0
    mean: float | None = None
    std: float | None = None
    zeros: float | None = None
    bins: list[int] = []
    grad: float | None = None
    update: float | None = None
    notes: list[str] = []


class BatchProfile(BaseModel):
    loss: float | None = None
    rows: list[Measurement] = []
    findings: list[Check] = []


class Result(BaseModel):
    profiles: list[BatchProfile] = []
    checks: list[Check] = []
    schema_version: str = "0.2"
    status: Literal["ok", "error"] = "ok"
    loaded_files: list[str] = []
    root: Node | None = None
    warnings: list[dict[str, str | int]] = []
    error: LoaderError | None = None

    _viewer_path: str | None = PrivateAttr(default=None)

    @property
    def viewer_path(self) -> str | None:
        """Snapshot filename on the machine running Python."""
        return self._viewer_path

    def _repr_pretty_(self, printer, cycle):
        if self.viewer_path:
            printer.text(f"NeuraTrace · {self.status}")
        else:
            printer.text(repr(self))

    _viewer_url: str | None = PrivateAttr(default=None)

    @property
    def viewer_url(self) -> str | None:
        """Workspace URL, file URL or notebook proxy path, excluded from inspection JSON."""
        return self._viewer_url
