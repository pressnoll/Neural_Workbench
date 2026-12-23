"""Prevent an incomplete viewer from reaching the package index."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class ViewerCheck(BuildHookInterface):
    def initialize(self, version, build_data):
        if version == "editable":
            return
        dist = Path(self.root) / "src" / "neuratrace" / "web_dist"
        snapshot = dist / "snapshot.html"
        if not (
            (dist / "index.html").is_file()
            and any((dist / "assets").glob("index-*.js"))
            and any((dist / "assets").glob("index-*.css"))
            and snapshot.is_file()
            and snapshot.read_text(encoding="utf-8").count("__NT_REPORT__") == 1
        ):
            raise RuntimeError("Build the viewer first with pnpm -C web build")
