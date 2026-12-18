from typing import Literal

from pydantic import BaseModel, Field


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


class Node(BaseModel):
    id: str
    class_name: str = Field(serialization_alias="class", validation_alias="class")
    param_count: int
    extra_repr: str
    own_params: list[Parameter]
    children: list["Node"]
    groups: list[RolledGroup] = []


class LoaderError(BaseModel):
    type: str
    message: str
    file: str | None = None
    line: int | None = None
    hint: str | None = None


class Result(BaseModel):
    schema_version: str = "0.1"
    status: Literal["ok", "error"] = "ok"
    loaded_files: list[str] = []
    root: Node | None = None
    warnings: list[dict[str, str]] = []
    error: LoaderError | None = None
