"""Drive an ectype-mcp server over stdio, the way an MCP client does.

    python scripts/call_tool.py --root DIR --list
        print the tool list (name, title, description, input schema, annotations) and the
        server instructions as JSON: exactly what a client hands to a model.
    python scripts/call_tool.py --root DIR TOOL ARGS.json
        call TOOL with the JSON object in ARGS.json and print the result text; exit 1 when the
        result is an error.

The server is started as a subprocess (`python -m ectype_mcp --root DIR`) and spoken to over
stdin/stdout with the official MCP Python SDK client.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import anyio
from mcp import Client, StdioServerParameters


def _params(roots: list[str]) -> StdioServerParameters:
    args = ["-m", "ectype_mcp"]
    for r in roots:
        args += ["--root", r]
    env = dict(os.environ)
    env.setdefault("POLARS_MAX_THREADS", "4")
    return StdioServerParameters(command=sys.executable, args=args, env=env)


async def _list(roots: list[str], out_file: str | None) -> int:
    async with Client(_params(roots)) as client:
        tools = await client.list_tools()
        out: dict[str, Any] = {
            "instructions": client.instructions,
            "tools": [t.model_dump(mode="json", by_alias=True, exclude_none=True,
                                   exclude={"output_schema"})
                      for t in tools.tools],
        }
    text = json.dumps(out, indent=2, ensure_ascii=False)
    if out_file:
        Path(out_file).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


async def _call(roots: list[str], tool: str, args_file: str) -> int:
    arguments = json.loads(Path(args_file).read_text(encoding="utf-8"))
    async with Client(_params(roots)) as client:
        result = await client.call_tool(tool, arguments)
    texts = [getattr(block, "text", "") for block in result.content]
    status = "ERROR" if result.is_error else "OK"
    print(f"[{status}]")
    for text in texts:
        try:
            print(json.dumps(json.loads(text), indent=2, ensure_ascii=False))
        except ValueError:
            print(text)
    return 1 if result.is_error else 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # results may hold non-ASCII text
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", action="append", required=True, help="allowed folder")
    parser.add_argument("--list", action="store_true", help="print the tool list")
    parser.add_argument("--out", help="with --list: write the JSON to this file (UTF-8)")
    parser.add_argument("tool", nargs="?")
    parser.add_argument("args_file", nargs="?")
    ns = parser.parse_args()
    if ns.list:
        return anyio.run(_list, ns.root, ns.out)
    if not ns.tool or not ns.args_file:
        parser.error("give TOOL and ARGS.json, or --list")
    return anyio.run(_call, ns.root, ns.tool, ns.args_file)


if __name__ == "__main__":
    raise SystemExit(main())
