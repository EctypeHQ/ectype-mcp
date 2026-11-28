"""Command-line entry point: ``ectype-mcp`` / ``python -m ectype_mcp``."""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence

from ectype_mcp.config import parse_args


def main(argv: Sequence[str] | None = None) -> int:
    settings = parse_args(argv)
    # stdout carries the protocol; logs go to stderr only.
    logging.basicConfig(
        stream=sys.stderr,
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    from ectype_mcp.server import build_server

    build_server(settings).run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
