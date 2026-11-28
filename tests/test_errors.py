from __future__ import annotations

import pytest

from ectype_mcp.errors import (
    EngineError,
    InputError,
    LimitError,
    PathError,
    SpecError,
    UserFacingError,
    clip,
    unreadable_table,
)


@pytest.mark.parametrize("cls", [PathError, LimitError, InputError, SpecError, EngineError])
def test_hierarchy(cls: type[UserFacingError]) -> None:
    assert issubclass(cls, UserFacingError)
    assert str(cls("what is wrong. what to do.")) == "what is wrong. what to do."


def test_unreadable_table_message() -> None:
    err = unreadable_table("the table 'orders.csv'")
    assert isinstance(err, InputError)
    assert str(err) == (
        "Could not read the table 'orders.csv' as a table. The parser's message is not shown "
        "because it can quote cell values; check that the file's format matches its extension "
        "and that it is UTF-8."
    )


def test_clip_collapses_whitespace() -> None:
    assert clip("  a\n\tb   c \r\n") == "a b c"


def test_clip_short_text_unchanged() -> None:
    assert clip("hello", 5) == "hello"


def test_clip_long_text() -> None:
    out = clip("x" * 500)
    assert len(out) == 300
    assert out.endswith("…")
    assert clip("abcdef", 4) == "abc…"


def test_clip_bad_limit() -> None:
    with pytest.raises(ValueError):
        clip("a", 0)
