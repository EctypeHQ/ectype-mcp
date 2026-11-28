"""User-facing error types and message helpers.

Every error a model can act on is a :class:`UserFacingError`. Its message is safe to show (it never
quotes cell values) and says what is wrong, then what to do. This module is engine-agnostic: it
imports neither ``ectype`` nor ``mcp``.
"""

from __future__ import annotations

__all__ = [
    "EngineError",
    "InputError",
    "LimitError",
    "PathError",
    "SpecError",
    "UserFacingError",
    "clip",
    "unreadable_table",
]


class UserFacingError(Exception):
    """Message is safe and useful to show to the model: what is wrong, then what to do."""


class PathError(UserFacingError):
    """A path is outside the allowed roots, missing, of the wrong kind, or already exists."""


class LimitError(UserFacingError):
    """A request or file is over a configured limit."""


class InputError(UserFacingError):
    """A bad argument or argument combination."""


class SpecError(UserFacingError):
    """A problem in a table spec."""


class EngineError(UserFacingError):
    """The engine refused the request."""


def unreadable_table(label: str) -> UserFacingError:
    """The error for a table that could not be parsed.

    The parser's own message is deliberately dropped: parsers quote cell values, which may be
    personal data. Log the detail to stderr instead.
    """
    return InputError(
        f"Could not read {label} as a table. The parser's message is not shown because it can "
        "quote cell values; check that the file's format matches its extension and that it is "
        "UTF-8."
    )


def clip(text: str, limit: int = 300) -> str:
    """Collapse all whitespace to single spaces and clip to ``limit`` characters with an ellipsis."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1].rstrip() + "…"
