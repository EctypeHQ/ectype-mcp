from __future__ import annotations

import os
from pathlib import Path

import pytest

from ectype_mcp import __version__
from ectype_mcp.config import Limits, Settings, parse_args


def test_defaults_use_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    settings = parse_args([])
    assert settings.roots == (tmp_path.resolve(),)
    assert settings.limits == Limits()
    assert settings.log_level == "WARNING"


def test_repeated_roots_keep_order(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    settings = parse_args(["--root", str(b), "--root", str(a)])
    assert settings.roots == (b.resolve(), a.resolve())


def test_duplicate_roots_removed(tmp_path: Path) -> None:
    a = tmp_path / "a"
    a.mkdir()
    variants = [str(a), str(a / "." / "x" / ".."), str(a) + "/"]
    if os.name == "nt":
        variants.append(str(a).upper())
    settings = parse_args([arg for v in variants for arg in ("--root", v)])
    assert settings.roots == (a.resolve(),)


def test_missing_root_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        parse_args(["--root", str(tmp_path / "nope")])
    assert info.value.code == 2
    assert "does not exist" in capsys.readouterr().err


def test_root_that_is_a_file_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "f.txt"
    f.write_text("x")
    with pytest.raises(SystemExit) as info:
        parse_args(["--root", str(f)])
    assert info.value.code == 2
    assert "not a folder" in capsys.readouterr().err


def test_limit_flags(tmp_path: Path) -> None:
    settings = parse_args(
        [
            "--root", str(tmp_path),
            "--max-rows", "10",
            "--max-cells", "100",
            "--max-input-mb", "3",
            "--max-fingerprint-mb", "2",
            "--log-level", "DEBUG",
        ]
    )
    assert settings.limits.max_rows == 10
    assert settings.limits.max_cells == 100
    assert settings.limits.max_input_bytes == 3 * 1024 * 1024
    assert settings.limits.max_fingerprint_bytes == 2 * 1024 * 1024
    assert settings.limits.max_spec_bytes == Limits().max_spec_bytes
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize("value", ["0", "-5", "abc", "1.5"])
def test_numeric_flags_must_be_positive_ints(tmp_path: Path, value: str) -> None:
    with pytest.raises(SystemExit) as info:
        parse_args(["--root", str(tmp_path), "--max-rows", value])
    assert info.value.code == 2


def test_bad_log_level(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as info:
        parse_args(["--root", str(tmp_path), "--log-level", "TRACE"])
    assert info.value.code == 2


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        parse_args(["--version"])
    assert info.value.code == 0
    assert capsys.readouterr().out.strip() == f"ectype-mcp {__version__}"


def test_help_mentions_stdio_and_roots(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--help"])
    out = capsys.readouterr().out
    assert "stdio" in out
    assert "--root" in out and "confined" in out


def test_settings_requires_roots() -> None:
    with pytest.raises(ValueError):
        Settings(roots=())
