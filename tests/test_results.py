from __future__ import annotations

import json

import pydantic
import pytest
from mcp.types import TextContent

from ectype_mcp.results import ResultTooLarge, capped, tool_result


class Payload(pydantic.BaseModel):
    output_path: str
    rows: int
    names: list[str]


def test_tool_result_text_and_structured_agree() -> None:
    payload = Payload(output_path="C:\\proj\\out.csv", rows=10, names=["a", "é"])
    result = tool_result(payload, max_chars=1000)
    assert not result.is_error
    assert len(result.content) == 1
    item = result.content[0]
    assert isinstance(item, TextContent)
    assert json.loads(item.text) == result.structured_content
    assert result.structured_content == payload.model_dump(mode="json")
    assert "é" in item.text  # ensure_ascii=False
    assert ", " not in item.text and ": " not in item.text  # compact


def test_tool_result_size_cap() -> None:
    payload = Payload(output_path="x", rows=1, names=["n" * 100] * 50)
    with pytest.raises(ResultTooLarge) as info:
        tool_result(payload, max_chars=200)
    assert info.value.limit == 200
    assert info.value.size > 200
    assert isinstance(info.value, RuntimeError)


def test_tool_result_exactly_at_cap() -> None:
    payload = Payload(output_path="x", rows=1, names=[])
    text_len = len(json.dumps(payload.model_dump(mode="json"), separators=(",", ":")))
    tool_result(payload, max_chars=text_len)
    with pytest.raises(ResultTooLarge):
        tool_result(payload, max_chars=text_len - 1)


def test_capped() -> None:
    assert capped([1, 2, 3, 4, 5], 2) == ([1, 2], 3)
    assert capped([1, 2], 5) == ([1, 2], 0)
    assert capped([], 3) == ([], 0)
    assert capped((1, 2, 3), 0) == ([], 3)
    with pytest.raises(ValueError):
        capped([1], -1)
