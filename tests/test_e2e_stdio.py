"""End to end: start the server over stdio and drive it with the official MCP client.

author -> generate -> validate, in the 2026-07-28 (stateless) mode and in the older
handshake mode, plus determinism of the written file.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import Client, StdioServerParameters

from ectype_mcp.tools import EXAMPLE_SPEC

EXPECTED_TOOLS = {
    "create_table_from_spec", "profile_table", "generate_rows", "validate_rows",
    "compare_fingerprints", "describe_table", "inspect_fingerprint",
}


def _params(root: Path) -> StdioServerParameters:
    env = dict(os.environ)
    env.setdefault("POLARS_MAX_THREADS", "4")
    return StdioServerParameters(command=sys.executable,
                                 args=["-m", "ectype_mcp", "--root", str(root)], env=env)


async def _call(client: Client, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    result = await client.call_tool(tool, args)
    text = "".join(getattr(b, "text", "") for b in result.content)
    assert not result.is_error, f"{tool} failed: {text}"
    assert isinstance(result.structured_content, dict)
    assert json.loads(text) == result.structured_content
    return result.structured_content


async def _flow(root: Path, mode: str) -> None:
    async with Client(_params(root), mode=mode) as client:  # type: ignore[arg-type]
        if mode == "legacy":
            assert client.protocol_version != "2026-07-28"
        else:
            assert client.protocol_version == "2026-07-28"
        listed = await client.list_tools()
        assert {t.name for t in listed.tools} == EXPECTED_TOOLS
        for t in listed.tools:
            assert t.annotations is not None and t.annotations.open_world_hint is False
            assert t.output_schema is not None
        assert client.instructions and str(root) in client.instructions

        created = await _call(client, "create_table_from_spec", {
            "spec": EXAMPLE_SPEC, "output_path": f"{mode}/orders.csv", "rows": 3000, "seed": 7})
        assert created["rows"] == 3000
        assert Path(created["output_path"]).is_file()
        assert Path(created["fingerprint_path"]).is_file()
        assert created["validation"]["passed"] is True
        assert [c["name"] for c in created["columns"]][-1] == "total"

        more = await _call(client, "generate_rows", {
            "fingerprint_path": f"{mode}/orders.dfp", "output_path": f"{mode}/more.parquet",
            "rows": 4000, "seed": 8})
        assert more["rows"] == 4000 and more["origin"] == "authored"

        checked = await _call(client, "validate_rows", {
            "fingerprint_path": f"{mode}/orders.dfp", "table_path": f"{mode}/more.parquet"})
        assert checked["validation"]["passed"] is True

        # same spec and seed -> same bytes
        first = Path(created["output_path"]).read_bytes()
        again = await _call(client, "create_table_from_spec", {
            "spec": EXAMPLE_SPEC, "output_path": f"{mode}/orders.csv", "rows": 3000, "seed": 7,
            "overwrite": True})
        assert Path(again["output_path"]).read_bytes() == first

        refused = await client.call_tool("generate_rows", {
            "fingerprint_path": f"{mode}/orders.dfp", "output_path": "../escape.csv"})
        assert refused.is_error
        assert "outside" in "".join(getattr(b, "text", "") for b in refused.content)


@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_stdio_author_generate_validate(tmp_path: Path, mode: str) -> None:
    root = tmp_path / "root"
    root.mkdir()
    anyio.run(_flow, root, mode)
    assert not (tmp_path / "escape.csv").exists()
    leftovers = [p.name for p in root.rglob("*.tmp*")]
    assert leftovers == []
