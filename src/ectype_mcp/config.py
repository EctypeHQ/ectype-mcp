"""Server configuration: limits, settings and command-line parsing."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ectype_mcp import __version__

__all__ = ["Limits", "Settings", "parse_args"]

_MB = 1024 * 1024
_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


@dataclass(frozen=True)
class Limits:
    max_rows: int = 1_000_000  # rows per call
    max_cells: int = 50_000_000  # rows x columns per call
    max_input_bytes: int = 256 * _MB  # a table file we read
    max_fingerprint_bytes: int = 64 * _MB  # a .dfp file we load
    max_spec_bytes: int = 256 * 1024  # a spec (inline JSON or spec file)
    max_spec_columns: int = 500
    max_result_chars: int = 16_000  # one tool result, serialised


@dataclass(frozen=True)
class Settings:
    roots: tuple[Path, ...]  # absolute, resolved, existing directories; never empty
    limits: Limits = field(default_factory=Limits)
    log_level: str = "WARNING"

    def __post_init__(self) -> None:
        if not self.roots:
            raise ValueError("Settings.roots must not be empty")


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive whole number, got {text!r}") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive whole number, got {text!r}")
    return value


def _build_parser() -> argparse.ArgumentParser:
    defaults = Limits()
    parser = argparse.ArgumentParser(
        prog="ectype-mcp",
        description=(
            "An MCP server for Ectype: create and check realistic synthetic tables locally. "
            "It speaks the Model Context Protocol over stdio (stdin/stdout) and opens no port."
        ),
        epilog=(
            "All file access is confined to the --root folders (default: the current working "
            "directory); relative paths resolve against the first root. Logs go to stderr."
        ),
    )
    parser.add_argument(
        "--root",
        dest="roots",
        action="append",
        metavar="DIR",
        help="a folder the server may read and write (repeatable; default: the current directory)",
    )
    parser.add_argument(
        "--max-rows",
        type=_positive_int,
        default=defaults.max_rows,
        metavar="N",
        help=f"most rows per call (default: {defaults.max_rows:,})",
    )
    parser.add_argument(
        "--max-cells",
        type=_positive_int,
        default=defaults.max_cells,
        metavar="N",
        help=f"most cells (rows x columns) per call (default: {defaults.max_cells:,})",
    )
    parser.add_argument(
        "--max-input-mb",
        type=_positive_int,
        default=defaults.max_input_bytes // _MB,
        metavar="N",
        help=f"largest table file read, in MB (default: {defaults.max_input_bytes // _MB})",
    )
    parser.add_argument(
        "--max-fingerprint-mb",
        type=_positive_int,
        default=defaults.max_fingerprint_bytes // _MB,
        metavar="N",
        help=(
            "largest fingerprint (.dfp) file loaded, in MB "
            f"(default: {defaults.max_fingerprint_bytes // _MB})"
        ),
    )
    parser.add_argument(
        "--log-level",
        choices=_LOG_LEVELS,
        default="WARNING",
        help="stderr log level (default: WARNING)",
    )
    parser.add_argument("--version", action="version", version=f"ectype-mcp {__version__}")
    return parser


def _resolve_roots(parser: argparse.ArgumentParser, raw_roots: Sequence[str] | None) -> tuple[Path, ...]:
    if not raw_roots:
        return (Path.cwd().resolve(),)
    roots: list[Path] = []
    seen: set[str] = set()
    for raw in raw_roots:
        if not raw.strip():
            parser.error("--root must not be empty")
        try:
            path = Path(raw).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(f"--root '{raw}' could not be resolved: {exc}")
        if not path.exists():
            parser.error(f"--root '{raw}' does not exist; create the folder or pass another one")
        if not path.is_dir():
            parser.error(f"--root '{raw}' is not a folder; pass a directory")
        key = os.path.normcase(str(path))
        if key in seen:
            continue
        seen.add(key)
        roots.append(path)
    return tuple(roots)


def parse_args(argv: Sequence[str] | None = None) -> Settings:
    """Parse command-line arguments into :class:`Settings` (exits with status 2 on errors)."""
    parser = _build_parser()
    ns = parser.parse_args(None if argv is None else list(argv))
    roots = _resolve_roots(parser, ns.roots)
    limits = Limits(
        max_rows=ns.max_rows,
        max_cells=ns.max_cells,
        max_input_bytes=ns.max_input_mb * _MB,
        max_fingerprint_bytes=ns.max_fingerprint_mb * _MB,
    )
    return Settings(roots=roots, limits=limits, log_level=ns.log_level)
