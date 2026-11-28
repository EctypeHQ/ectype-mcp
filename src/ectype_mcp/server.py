"""Build the MCP server: tools, instructions and tidy schemas."""

from __future__ import annotations

import copy
import logging
from typing import Any

from mcp.server import MCPServer

from ectype_mcp import __version__, engine
from ectype_mcp.config import Settings
from ectype_mcp.sandbox import Sandbox
from ectype_mcp.tools import ServerState, build_tools

log = logging.getLogger(__name__)

SERVER_NAME = "ectype"


def instructions(settings: Settings, sandbox: Sandbox) -> str:
    roots = sandbox.describe_roots()
    return (
        "Ectype makes realistic synthetic tables on this machine and checks them. Results are "
        "file paths and short summaries, never rows: open the output file to see the data.\n"
        "- No data yet: create_table_from_spec (one call: rows file, fingerprint, checks).\n"
        "- A real table: describe_table shows its structure, profile_table learns a "
        "fingerprint, generate_rows makes look-alike rows. Cell values of real tables never "
        "appear in results.\n"
        "- validate_rows checks rows against a fingerprint; compare_fingerprints detects drift; "
        "inspect_fingerprint shows what a .dfp holds.\n"
        f"Files must be inside: {roots}. Relative paths start at {sandbox.roots[0]}. "
        "Existing files are kept unless overwrite is true. "
        f"Limits per call: {settings.limits.max_rows:,} rows and "
        f"{settings.limits.max_cells:,} cells."
    )


def _strip_titles(schema: Any, *, inputs: bool = False) -> Any:
    """Tidy a pydantic JSON Schema for a model reader.

    Removes generated "title" keywords (property *names* called "title" are kept). For input
    schemas (``inputs=True``) it also writes an optional argument `X | None = None` as plain `X`
    without the null branch and the null default: a model never needs to send null, and
    leaving the argument out means the same. Output schemas keep their null branches, since
    structured results do carry nulls.
    """
    if isinstance(schema, dict):
        any_of = schema.get("anyOf")
        if (inputs and isinstance(any_of, list) and len(any_of) == 2
                and {"type": "null"} in any_of and schema.get("default", 0) is None):
            other = next(s for s in any_of if s != {"type": "null"})
            rest = {k: v for k, v in schema.items() if k not in ("anyOf", "default")}
            return _strip_titles({**other, **rest}, inputs=inputs)
        out: dict[str, Any] = {}
        for key, value in schema.items():
            if key == "title" and isinstance(value, str):
                continue
            if inputs and key == "default" and value is None:
                continue
            if key in ("properties", "$defs", "definitions", "patternProperties"):
                out[key] = {k: _strip_titles(v, inputs=inputs) for k, v in value.items()}
            else:
                out[key] = _strip_titles(value, inputs=inputs)
        return out
    if isinstance(schema, list):
        return [_strip_titles(v, inputs=inputs) for v in schema]
    return schema


def build_server(settings: Settings) -> MCPServer:
    """An ``MCPServer`` with the seven tools, confined to ``settings.roots``."""
    if not engine.engine_supported():
        log.warning("ectype %s is outside the tested range %s; the server may misbehave",
                    engine.ENGINE_VERSION, engine.SUPPORTED_ENGINE)
    sandbox = Sandbox(settings.roots)
    state = ServerState(settings=settings, sandbox=sandbox)
    tools = build_tools(state)
    for tool in tools:
        tool.parameters = _strip_titles(copy.deepcopy(tool.parameters), inputs=True)
        meta = tool.fn_metadata
        if meta.output_schema is not None:
            meta.output_schema = _strip_titles(meta.output_schema)
    level = settings.log_level if settings.log_level in ("DEBUG", "INFO", "WARNING",
                                                          "ERROR") else "WARNING"
    return MCPServer(
        SERVER_NAME,
        title="Ectype",
        description="Realistic synthetic tables for agents, made and checked locally.",
        instructions=instructions(settings, sandbox),
        version=__version__,
        tools=tools,
        log_level=level,  # type: ignore[arg-type]
        subscriptions=False,
    )
