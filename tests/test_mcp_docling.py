import sys
import tempfile
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")
import anyio
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError

from d2md import _backend_process, _mcp_docling, mcp_server

# Run the real CLI, transport and worker without downloading a model in CI.
_CLI = """
import importlib
from d2md import cli, _mcp_docling
cli.ensure_docling_available = lambda: None
importlib.import_module("d2md.convert").ensure_docling_available = lambda: None
raise SystemExit(_mcp_docling._cli_main())
"""
_WORKER = """
import importlib, os, time
from pathlib import Path
from d2md import _backend_process

def convert(path, *args, **kwargs):
    root = Path(os.environ["TEST_ROOT"])
    with (root / "calls").open("a") as log:
        print(os.getpid(), file=log)
    if (root / "crash").exists():
        os._exit(7)
    if (root / "block").exists():
        time.sleep(60)
    return "worker %s converted this document" % os.getpid()

_backend_process._GPU_IDLE_SECONDS = 0.1
_backend_process._trim_gpu_cache = lambda: (Path(os.environ["TEST_ROOT"]) / "trim").touch()
importlib.import_module("d2md.convert")._via_docling = convert
raise SystemExit(_backend_process.main())
"""


@pytest.fixture
def document(tmp_path, monkeypatch):
    from reportlab.pdfgen.canvas import Canvas

    root = tmp_path.resolve()
    source = root / "report.pdf"
    canvas = Canvas(str(source))
    canvas.drawString(10, 50, "Hello")
    canvas.save()
    scratch = root / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setenv("TEST_ROOT", str(root))
    monkeypatch.setattr(_mcp_docling, "_CLI", [sys.executable, "-I", "-c", _CLI])
    monkeypatch.setattr(
        _mcp_docling,
        "_WORKER",
        [sys.executable, "-I", "-c", _WORKER, "--worker", "docling", "--trim-idle"],
    )
    return source


def test_reuses_docling_across_cli_processes_and_closes_on_disconnect(document):
    async def run():
        server = mcp_server.build_server([document.parent])
        async with Client(server) as client:
            for i in range(2):
                if i:
                    with anyio.fail_after(5):
                        while not (document.parent / "trim").exists():
                            await anyio.sleep(0.02)
                result = await client.call_tool(
                    "convert_document", {"path": str(document), "docling": True}
                )
                assert not result.is_error, result.content
        first, second = (document.parent / "calls").read_text().splitlines()
        assert first == second
        assert not list((document.parent / "scratch").iterdir())

    anyio.run(run)


def test_worker_crash_fails_once_and_next_request_gets_a_new_worker(document):
    async def run():
        session = _mcp_docling.DoclingSession()
        args = ["--stdout", "--docling", "--", str(document)]
        marker = document.parent / "crash"
        async with session.lifespan(None):
            marker.touch()
            with pytest.raises(ToolError, match="closed its protocol pipe"):
                await mcp_server._run(args, 10, session)
            assert not list((document.parent / "scratch").iterdir())
            marker.unlink()
            result = await mcp_server._run(args, 10, session)
            first, second = (document.parent / "calls").read_text().splitlines()
            assert first != second and second in result

    anyio.run(run)


def test_queue_timeout_and_active_cancellation_clean_up(document):
    async def run():
        session = _mcp_docling.DoclingSession()
        args = ["--stdout", "--docling", "--", str(document)]
        (document.parent / "block").touch()
        calls = document.parent / "calls"
        async with session.lifespan(None):
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(mcp_server._run, args, 30, session)
                with anyio.fail_after(10):
                    while not calls.exists():
                        await anyio.sleep(0.01)
                active = session._worker
                with pytest.raises(ToolError, match="timed out"):
                    await mcp_server._run(args, 0.05, session)
                assert active.poll() is None
                tasks.cancel_scope.cancel()
            assert active.poll() is not None
            assert not list((document.parent / "scratch").iterdir())
            assert len(calls.read_text().splitlines()) == 1
            (document.parent / "block").unlink()
            assert "converted" in await mcp_server._run(args, 10, session)

    anyio.run(run)


def test_idle_shutdown_and_restart(document, monkeypatch):
    monkeypatch.setattr(_mcp_docling, "_IDLE_SECONDS", 0.1)

    async def run():
        session = _mcp_docling.DoclingSession()
        args = ["--stdout", "--docling", "--", str(document)]
        async with session.lifespan(None):
            first = await mcp_server._run(args, 10, session)
            with anyio.fail_after(5):
                while list((document.parent / "scratch").iterdir()):
                    await anyio.sleep(0.02)
            second = await mcp_server._run(args, 10, session)
            assert first != second

    anyio.run(run)


def test_trim_releases_active_accelerators_only(monkeypatch):
    calls = []
    torch = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        mps=SimpleNamespace(
            synchronize=lambda: calls.append("sync"),
            empty_cache=lambda: calls.append("mps"),
        ),
        cuda=SimpleNamespace(
            is_initialized=lambda: True, empty_cache=lambda: calls.append("cuda")
        ),
        xpu=SimpleNamespace(is_initialized=lambda: False),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    _backend_process._trim_gpu_cache()
    assert calls == ["sync", "mps", "cuda"]
