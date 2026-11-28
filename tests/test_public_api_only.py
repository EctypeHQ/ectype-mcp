"""ectype-mcp must reach the engine only through ``engine.py`` and only through the engine's
public API, so engine refactors cannot silently break the server.

Rules (checked with ``ast``, not regexes):

* no module other than ``engine.py`` imports ``ectype`` or ``ectype.*`` in any form, including
  ``importlib.import_module("ectype...")`` and ``__import__("ectype...")``;
* ``engine.py`` imports only ``ectype`` itself and ``ectype.authoring`` (from which only
  ``build_from_spec``);
* no name imported from an ectype module starts with ``_`` (``__version__`` excepted);
* every attribute ``engine.py`` reads from the ``ectype`` module object is in ``ectype.__all__``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import ectype

SRC = Path(__file__).resolve().parents[1] / "src" / "ectype_mcp"
ENGINE = SRC / "engine.py"
ALLOWED_MODULES = {"ectype", "ectype.authoring"}
ALLOWED_FROM = {"ectype.authoring": {"build_from_spec"}}


def _is_ectype(module: str | None) -> bool:
    return module is not None and (module == "ectype" or module.startswith("ectype."))


def _modules() -> list[Path]:
    files = sorted(SRC.rglob("*.py"))
    assert ENGINE in files, "engine.py is missing"
    return files


def _ectype_imports(tree: ast.AST) -> list[tuple[str, list[str], int]]:
    """(module, imported names, line) for every ectype import in any form."""
    found: list[tuple[str, list[str], int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_ectype(alias.name):
                    found.append((alias.name, [], node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and _is_ectype(node.module):
                found.append((str(node.module), [a.name for a in node.names], node.lineno))
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else \
                func.id if isinstance(func, ast.Name) else None
            if name in {"import_module", "__import__"} and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) \
                        and _is_ectype(arg.value):
                    found.append((arg.value, ["<dynamic>"], node.lineno))
    return found


def _parse(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))


def test_only_engine_imports_ectype() -> None:
    offenders = [
        f"{p.relative_to(SRC)}:{line}: {module}"
        for p in _modules() if p != ENGINE
        for module, _names, line in _ectype_imports(_parse(p))
    ]
    assert not offenders, offenders


def test_engine_imports_only_the_allowlist() -> None:
    imports = _ectype_imports(_parse(ENGINE))
    assert any(m == "ectype" for m, _, _ in imports), "engine.py should import ectype"
    offenders = []
    for module, names, line in imports:
        if module not in ALLOWED_MODULES:
            offenders.append(f"line {line}: module {module}")
            continue
        if names and module in ALLOWED_FROM:
            offenders += [f"line {line}: {module}.{n}" for n in names
                          if n not in ALLOWED_FROM[module]]
        elif names and module == "ectype":
            offenders += [f"line {line}: from ectype import {n}" for n in names
                          if n not in ectype.__all__]
        if "<dynamic>" in names:
            offenders.append(f"line {line}: dynamic import of {module}")
    assert not offenders, offenders


def test_no_private_names_imported() -> None:
    offenders = [
        f"{p.relative_to(SRC)}:{line}: {module}.{n}"
        for p in _modules()
        for module, names, line in _ectype_imports(_parse(p))
        for n in names
        if n.startswith("_") and n not in {"__version__", "<dynamic>"}
    ]
    assert not offenders, offenders


def test_engine_reads_only_public_attributes() -> None:
    tree = _parse(ENGINE)
    # names bound to the ectype module object (import ectype / import ectype as x)
    aliases = {"ectype"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases |= {a.asname or a.name for a in node.names if a.name == "ectype"}
    read = {
        node.attr for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
        and node.value.id in aliases
    }
    assert read, "engine.py reads nothing from ectype?"
    missing = sorted(read - set(ectype.__all__))
    assert not missing, f"engine.py reads non-public ectype attributes: {missing}"


def test_the_checker_catches_violations() -> None:
    """The rules above are only as good as the parser: check it on known-bad snippets."""
    bad = [
        "import ectype",
        "import ectype.profiler",
        "from ectype.fingerprint.core import Fingerprint",
        "from ectype import _version",
        "import importlib\nimportlib.import_module('ectype.io')",
        "__import__('ectype')",
    ]
    for snippet in bad:
        assert _ectype_imports(ast.parse(snippet)), snippet
    assert not _ectype_imports(ast.parse("import ectype_mcp\nfrom ectype_mcp import engine"))
