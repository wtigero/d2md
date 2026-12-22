"""One Docling worker per MCP server, loaned to one isolated CLI at a time."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
from contextlib import asynccontextmanager, redirect_stdout

import anyio

_IDLE_SECONDS = 300
_WORKER = [
    sys.executable,
    "-I",
    "-m",
    "d2md._backend_process",
    "--worker",
    "docling",
    "--trim-idle",
]
_CLI = [sys.executable, "-I", "-m", "d2md._mcp_docling"]


def _environment(directory: str) -> dict[str, str]:
    return dict(os.environ, TMPDIR=directory, TMP=directory, TEMP=directory)


class DoclingSession:
    def __init__(self) -> None:
        self._gate = anyio.Lock()
        self._worker: subprocess.Popen[bytes] | None = None
        self._directory: tempfile.TemporaryDirectory | None = None
        self._timer: threading.Timer | None = None

    def _disarm(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer.join()
            self._timer = None

    def _stop(self) -> None:
        if self._worker is not None:
            with self._worker as worker:
                worker.kill()
            self._worker = None
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None

    @asynccontextmanager
    async def lifespan(self, server):
        try:
            yield
        finally:
            self._disarm()
            self._stop()

    def _start(self) -> subprocess.Popen[bytes]:
        if self._worker is None or self._worker.poll() is not None:
            self._stop()
            self._directory = tempfile.TemporaryDirectory(prefix="d2md-model-")
            self._worker = subprocess.Popen(
                _WORKER,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                env=dict(
                    _environment(self._directory.name),
                    ORT_DISABLE_TELEMETRY="1",
                    TOKENIZERS_PARALLELISM="false",
                ),
            )
        return self._worker

    async def run(self, args: list[str]) -> subprocess.CompletedProcess[bytes]:
        # The CLI and worker use separate roots. Killing a CLI skips its
        # finally blocks, so the server owns the entire request directory.
        async with self._gate:
            with tempfile.TemporaryDirectory(prefix="d2md-request-") as directory:
                self._disarm()
                output = anyio.Path(directory) / "output.md"
                try:
                    worker = self._start()
                    done = await anyio.run_process(
                        [*_CLI, str(output), *args],
                        stdin=worker.stdout,
                        stdout=worker.stdin,
                        env=_environment(directory),
                        check=False,
                    )
                    if done.returncode:
                        self._stop()
                        return done
                    done.stdout = await output.read_bytes()
                except BaseException:
                    # A cancelled CLI can leave an incomplete protocol frame.
                    self._stop()
                    raise
                self._timer = threading.Timer(_IDLE_SECONDS, self._stop)
                self._timer.daemon = True
                self._timer.start()
                return done


def _cli_main() -> int:
    from . import _backend_process, cli

    # Borrow the worker's pipes over standard handles (also on Windows).
    # Keep the CLI's own diagnostics and native library output off the protocol.
    reader = os.fdopen(os.dup(0), "rb", buffering=0)
    writer = os.fdopen(os.dup(1), "wb", buffering=0)
    with reader, writer, open(os.devnull, "r+b") as null:
        os.dup2(null.fileno(), 0)
        os.dup2(null.fileno(), 1)
        _backend_process._DISPATCHER._worker("docling").borrowed_pipes = writer, reader
        with (
            open(sys.argv[1], "x", encoding="utf-8", newline="") as output,
            redirect_stdout(output),
        ):
            return cli.main(sys.argv[2:])


if __name__ == "__main__":
    sys.exit(_cli_main())
