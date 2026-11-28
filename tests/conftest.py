"""Shared fixtures. Keep this small: it is shared by every test module."""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")  # before anything imports polars

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from ectype_mcp.config import Settings  # noqa: E402
from ectype_mcp.sandbox import Sandbox  # noqa: E402


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "root"
    path.mkdir()
    return path


@pytest.fixture
def settings(root: Path) -> Settings:
    return Settings(roots=(root.resolve(),))


@pytest.fixture
def sandbox(settings: Settings) -> Sandbox:
    return Sandbox(settings.roots)
