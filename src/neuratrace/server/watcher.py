import asyncio
import os
import signal
import sys
from contextlib import suppress
from pathlib import Path
from time import perf_counter

from watchfiles import awatch

from neuratrace.schema import LoaderError, Result


class Session:
    def __init__(
        self,
        file: Path,
        factory: str,
        inputs: list[str],
        timeout: float,
        watch: bool = False,
        editor: str = "vscode://file/{path}:{line}",
    ):
        self.file = file.resolve()
        self.factory = factory
        self.inputs = inputs
        self.timeout = timeout
        self.watch = watch
        self.paths = {self.file}
        self.process: asyncio.subprocess.Process | None = None
        self.state: dict = {
            "name": file.name,
            "status": "idle",
            "type": "idle",
            "result": None,
            "last_good": None,
            "revision": 0,
            "editor": editor,
        }
        self.listeners: set[asyncio.Event] = set()

    def publish(self, **data):
        self.state.update(data)
        for event in self.listeners:
            event.set()

    async def execute(self):
        cmd = [
            sys.executable,
            "-m",
            "neuratrace.runner.main",
            "--file",
            str(self.file),
            "--factory",
            self.factory,
            "--timeout",
            str(self.timeout),
        ]
        for spec in self.inputs:
            cmd.extend(["--input", spec])
        if self.watch:
            cmd.append("--warn-broadcast")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=os.name == "posix",
        )
        self.process = proc
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), self.timeout)
            if proc.returncode:
                raise ValueError(f"Model worker exited with code {proc.returncode}")
            return Result.model_validate_json(out)
        finally:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                await proc.communicate()
            self.process = None

    async def refresh(self, delay: float):
        await asyncio.sleep(delay)
        start = perf_counter()
        self.publish(
            type="running", status="running", revision=self.state["revision"] + 1
        )
        try:
            result = await self.execute()
            status = result.status
        except asyncio.TimeoutError:
            status = "timeout"
            result = Result(
                status="error",
                error=LoaderError(
                    type="TimeoutExpired",
                    file=str(self.file),
                    message=f"Model timed out after {self.timeout:g} seconds.",
                ),
            )
        except (ValueError, OSError) as exc:
            status = "error"
            result = Result(
                status="error",
                error=LoaderError(
                    type=type(exc).__name__, file=str(self.file), message=str(exc)
                ),
            )
        paths = {Path(p) for p in result.loaded_files}
        self.paths = ({self.file} if status == "ok" else self.paths) | paths
        value = result.model_dump(by_alias=True)
        self.publish(
            type="result" if status == "ok" else "error",
            status=status,
            result=value,
            last_good=value if status == "ok" else self.state["last_good"],
            duration_ms=round((perf_counter() - start) * 1000),
        )

    async def run(self):
        job = asyncio.create_task(self.refresh(0))

        async def stop():
            job.cancel()
            with suppress(asyncio.CancelledError):
                await job

        try:
            async for changes in awatch(
                self.file.parent,
                debounce=40,
                step=15,
                rust_timeout=250,
                watch_filter=lambda _, p: Path(p) in self.paths,
            ):
                if changes:
                    await stop()
                    job = asyncio.create_task(self.refresh(0.3))
        finally:
            await stop()
