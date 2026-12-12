import sys

import pytest

pytest.importorskip("mcp")
import anyio  # noqa: E402
from mcp import Client  # noqa: E402

from d2md import mcp_server  # noqa: E402


SECRET = "outside the allowed directory"


def call(server, name, arguments=None):
    async def run():
        async with Client(server) as client:
            return await client.call_tool(name, arguments or {})

    return anyio.run(run)


def text(result) -> str:
    return "".join(block.text for block in result.content if block.type == "text")


@pytest.fixture
def layout(tmp_path):
    root = (tmp_path / "docs").resolve()
    root.mkdir()
    (root / "sub").mkdir()
    (root / "note.txt").write_text("สวัสดี allowed content\n", encoding="utf-8")
    outside = tmp_path.resolve() / "secret.txt"
    outside.write_text(SECRET, encoding="utf-8")
    return root, outside


def test_converts_a_file_under_an_allowed_directory(layout):
    root, _ = layout
    result = call(
        mcp_server.build_server([root]),
        "convert_document",
        {"path": str(root / "note.txt")},
    )

    assert not result.is_error
    assert "สวัสดี allowed content" in text(result)


@pytest.mark.parametrize(
    "path",
    [
        lambda root, outside: str(outside),
        lambda root, outside: str(root / "sub" / ".." / ".." / outside.name),
        lambda root, outside: outside.name,
    ],
    ids=["absolute", "dotdot", "relative"],
)
def test_refuses_a_path_outside_the_allowed_directories(layout, path):
    root, outside = layout
    result = call(
        mcp_server.build_server([root]),
        "convert_document",
        {"path": path(root, outside)},
    )

    assert result.is_error
    assert SECRET not in text(result)


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_a_symlink_inside_an_allowed_directory_cannot_reach_outside(layout):
    root, outside = layout
    (root / "link.txt").symlink_to(outside)

    result = call(
        mcp_server.build_server([root]),
        "convert_document",
        {"path": str(root / "link.txt")},
    )

    assert result.is_error
    assert SECRET not in text(result)


def test_passes_options_and_the_cli_error_through(layout):
    root, _ = layout
    result = call(
        mcp_server.build_server([root]),
        "convert_document",
        {"path": str(root / "note.txt"), "ocr": True, "lang": "klingon"},
    )

    assert result.is_error
    assert "unknown script 'klingon'" in text(result)


def test_a_conversion_that_runs_too_long_is_stopped(layout):
    root, _ = layout
    result = call(
        mcp_server.build_server([root], timeout=0.001),
        "convert_document",
        {"path": str(root / "note.txt")},
    )

    assert result.is_error
    assert "timed out" in text(result)


def test_capabilities_name_the_allowed_directories(layout):
    root, _ = layout
    result = call(mcp_server.build_server([root]), "capabilities")

    assert not result.is_error
    payload = result.structured_content
    assert payload["schema_version"] == 1
    assert payload["allowed_directories"] == [str(root)]
    assert "installed" in payload["ocr"]


def test_refuses_to_start_without_an_existing_directory(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        mcp_server.main([str(tmp_path / "missing")])

    assert exit_info.value.code == 2
    assert "not a directory" in capsys.readouterr().err
