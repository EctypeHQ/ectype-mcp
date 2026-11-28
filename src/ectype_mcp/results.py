"""Tool results: compact JSON text plus structured content, with a hard size cap."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TypeVar

import pydantic
from mcp.types import CallToolResult, TextContent

__all__ = ["ResultTooLarge", "capped", "tool_result"]

T = TypeVar("T")


class ResultTooLarge(RuntimeError):
    """A serialised result is over the cap. This is a bug in the caller: summaries must cap lists."""

    def __init__(self, size: int, limit: int) -> None:
        super().__init__(f"tool result is {size} characters, over the cap of {limit}")
        self.size = size
        self.limit = limit


def tool_result(payload: pydantic.BaseModel, *, max_chars: int) -> CallToolResult:
    """Serialise ``payload`` as compact JSON text and as structured content.

    Raises :class:`ResultTooLarge` if the JSON text is longer than ``max_chars``.
    """
    data = payload.model_dump(mode="json")
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if len(text) > max_chars:
        raise ResultTooLarge(len(text), max_chars)
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=data)


def capped(items: Sequence[T], limit: int) -> tuple[list[T], int]:
    """Return the first ``limit`` items and the number of items left out."""
    if limit < 0:
        raise ValueError("limit must not be negative")
    kept = list(items[:limit])
    return kept, len(items) - len(kept)
