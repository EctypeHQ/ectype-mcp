"""Path confinement and safe output writing (security-critical).

Every path a tool receives goes through :class:`Sandbox`. A path is checked lexically first
(control characters, device names, alternate data streams, Windows-reserved characters), then
lexically against the roots (so nothing outside a root is ever touched, not even to resolve it),
then resolved with symlinks and junctions followed and checked against the roots again.

:class:`OutputBatch` writes the outputs of one call to temporary files next to their destinations
and moves them into place at the end, without replacing anything unless asked to.
"""

from __future__ import annotations

import contextlib
import os
import re
import secrets
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType

from ectype_mcp.errors import LimitError, PathError

__all__ = [
    "FINGERPRINT_SUFFIXES",
    "SPEC_SUFFIXES",
    "TABLE_INPUT_SUFFIXES",
    "TABLE_OUTPUT_SUFFIXES",
    "OutputBatch",
    "Sandbox",
]

TABLE_INPUT_SUFFIXES = frozenset(
    {".csv", ".tsv", ".parquet", ".pq", ".arrow", ".feather", ".ipc", ".json", ".ndjson", ".jsonl"}
)
TABLE_OUTPUT_SUFFIXES = frozenset({".csv", ".parquet"})
FINGERPRINT_SUFFIXES = frozenset({".dfp"})
SPEC_SUFFIXES = frozenset({".json"})

MAX_PATH_CHARS = 4096

_IS_WINDOWS = os.name == "nt"
_SUPERSCRIPT_DIGITS = "\u00b9\u00b2\u00b3"  # Windows also treats COM¹ .. LPT³ as devices
_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$"}
    | {f"{base}{d}" for base in ("COM", "LPT") for d in "123456789" + _SUPERSCRIPT_DIGITS}
)
# Characters Windows does not allow in file names (besides ':' and control characters, which are
# checked separately). '?' and '*' are wildcards; '"', '<', '>' and '|' are reserved.
_RESERVED_CHARS = frozenset('<>"|?*')
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")
_SEPARATORS = re.compile(r"[\\/]")


def _fmt_size(n_bytes: int) -> str:
    if n_bytes >= 1024 * 1024:
        return f"{n_bytes / (1024 * 1024):.4g} MB"
    return f"{n_bytes / 1024:.4g} KB"


def _norm_parts(path: Path | str) -> tuple[str, ...]:
    """Normalised components for comparison (case-folded and separator-unified on Windows)."""
    return Path(os.path.normcase(os.path.normpath(str(path)))).parts


def _is_strictly_inside(parts: tuple[str, ...], root_parts: tuple[str, ...]) -> bool:
    return len(parts) > len(root_parts) and parts[: len(root_parts)] == root_parts


def _component_problem(component: str) -> str | None:
    """Why a single path component is not allowed, or None if it is fine."""
    if component in ("", ".", ".."):
        return None
    if component[-1] in ". ":
        # Windows silently strips trailing dots and spaces, so the name on disk would differ.
        return f"the name '{component}' ends with a dot or a space"
    stem = component.split(".", 1)[0].rstrip(" ").upper()
    if stem in _DEVICE_NAMES:
        return f"'{component}' is a reserved Windows device name"
    return None


class Sandbox:
    """Confines every path to a fixed set of root folders."""

    def __init__(self, roots: Sequence[Path]) -> None:
        if not roots:
            raise ValueError("Sandbox needs at least one root")
        resolved: list[Path] = []
        lexical: list[tuple[str, ...]] = []
        seen: set[tuple[str, ...]] = set()
        for root in roots:
            path = Path(root).resolve(strict=True)
            if not path.is_dir():
                raise ValueError(f"root {str(root)!r} is not a directory")
            key = _norm_parts(path)
            if key in seen:
                continue
            seen.add(key)
            resolved.append(path)
            lexical.append(key)
            # The root as given (absolute, unresolved) is also accepted in the lexical pre-check,
            # so a root reached through a link or substituted drive can be named either way. The
            # final check is always against the resolved roots.
            given = _norm_parts(Path(os.path.abspath(root)))
            if given != key:
                lexical.append(given)
        self._roots = tuple(resolved)
        self._root_parts = tuple(_norm_parts(r) for r in resolved)
        self._lexical_root_parts = tuple(lexical)

    @property
    def roots(self) -> tuple[Path, ...]:
        return self._roots

    def describe_roots(self) -> str:
        return ", ".join(str(r) for r in self._roots)

    # -- checks ------------------------------------------------------------------------------

    def _fail(self, what: str, raw: str, problem: str, fix: str) -> PathError:
        return PathError(f"{what} '{_printable(raw)}' is not allowed: {problem}. {fix}")

    def _check_text(self, raw: str, what: str) -> None:
        if not isinstance(raw, str):
            raise PathError(f"{what} must be a string path.")
        if not raw.strip():
            raise PathError(f"{what} is empty. Give a file path inside {self.describe_roots()}.")
        if len(raw) > MAX_PATH_CHARS:
            raise PathError(
                f"{what} is {len(raw)} characters long, over the limit of {MAX_PATH_CHARS}. "
                "Use a shorter path."
            )
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
            raise self._fail(
                what, raw, "it contains a control character (such as NUL or a newline)",
                "Remove it and try again.",
            )
        if raw.startswith(("\\\\?\\", "\\\\.\\", "//?/", "//./", "\\??\\")):
            raise self._fail(
                what, raw, "device and extended-length prefixes (\\\\?\\, \\\\.\\) are not accepted",
                "Use a plain path inside one of the allowed folders.",
            )
        if raw.startswith(("\\\\", "//")):
            # UNC paths would make the OS contact a network host while resolving them.
            raise self._fail(
                what, raw, "network (UNC) paths are not accepted",
                f"Use a path inside one of the allowed folders ({self.describe_roots()}).",
            )
        rest = raw
        if _DRIVE_PREFIX.match(raw):
            if not _IS_WINDOWS:
                raise self._fail(
                    what, raw, "drive-letter paths only work when the server runs on Windows",
                    f"Use a path inside one of the allowed folders ({self.describe_roots()}).",
                )
            if len(raw) == 2 or raw[2] not in "\\/":
                raise self._fail(
                    what, raw, "a drive letter must be followed by a separator (C:\\...)",
                    "Write the full path, or a path relative to the first allowed folder.",
                )
            rest = raw[2:]
        if ":" in rest:
            raise self._fail(
                what, raw, "':' is only allowed after a drive letter (alternate data streams "
                "such as 'file.csv:name' are refused)",
                "Remove the ':' from the path.",
            )
        bad = sorted(set(rest) & _RESERVED_CHARS)
        if bad:
            raise self._fail(
                what, raw, f"it contains {', '.join(repr(c) for c in bad)}, which Windows does "
                "not allow in file names",
                "Remove those characters.",
            )
        for component in _SEPARATORS.split(rest):
            problem = _component_problem(component)
            if problem:
                raise self._fail(what, raw, problem, "Choose another file name.")

    def _outside(self, what: str, raw: str) -> PathError:
        return PathError(
            f"{what} '{_printable(raw)}' is outside the folders this server may use "
            f"({self.describe_roots()}). Use a path inside one of them."
        )

    def _containing_root(self, parts: tuple[str, ...]) -> tuple[str, ...] | None:
        for root_parts in self._root_parts:
            if _is_strictly_inside(parts, root_parts):
                return root_parts
        return None

    def resolve(self, raw: str, *, what: str) -> Path:
        """Resolve ``raw`` to an absolute path strictly inside one of the roots, or raise."""
        self._check_text(raw, what)
        # A backslash separates folders on every system, as in the text checks above. Without
        # this, POSIX would take '..\\x.csv' as a file name and 'sub\\out.csv' would create a
        # file with a backslash in its name; with it, both mean the same on every system.
        candidate = Path(raw if _IS_WINDOWS else raw.replace("\\", "/"))
        if not candidate.is_absolute():
            if candidate.drive or candidate.root:
                # e.g. '\\x' on Windows: rooted on the current drive, not relative.
                raise self._outside(what, raw)
            candidate = self._roots[0] / candidate
        # Lexical pre-check: never touch the filesystem outside the roots.
        lexical = _norm_parts(candidate)
        if any(lexical == rp for rp in self._lexical_root_parts):
            raise self._root_itself(what, raw)
        if not any(_is_strictly_inside(lexical, rp) for rp in self._lexical_root_parts):
            raise self._outside(what, raw)
        try:
            resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError, ValueError):
            raise self._fail(
                what, raw, "it could not be resolved (a link loop or an invalid name?)",
                "Use a plain path inside one of the allowed folders.",
            ) from None
        parts = _norm_parts(resolved)
        if any(parts == rp for rp in self._root_parts):
            raise self._root_itself(what, raw)
        root_parts = self._containing_root(parts)
        if root_parts is None:
            raise self._outside(what, raw)
        # Links inside a root may lead to names that the text checks would have refused.
        for component in Path(resolved).parts[len(root_parts):]:
            if ":" in component or _component_problem(component):
                raise self._fail(
                    what, raw, "it leads to a reserved or invalid file name",
                    "Choose another file name.",
                )
        return resolved

    def _root_itself(self, what: str, raw: str) -> PathError:
        return PathError(
            f"{what} '{_printable(raw)}' is one of the server's root folders, not a file. "
            "Name a file inside it."
        )

    def _check_suffix(self, path: Path, raw: str, what: str, suffixes: frozenset[str]) -> None:
        if path.suffix.lower() not in suffixes:
            allowed = ", ".join(sorted(suffixes))
            raise PathError(
                f"{what} '{_printable(raw)}' has the wrong file type; expected one of: {allowed}. "
                "Use a path with one of those extensions."
            )

    def input_file(
        self, raw: str, *, what: str, suffixes: frozenset[str], max_bytes: int
    ) -> Path:
        """An existing regular file inside a root, with an allowed suffix and size."""
        path = self.resolve(raw, what=what)
        if not path.exists():
            raise PathError(
                f"{what} '{_printable(raw)}' does not exist. Check the path (relative paths "
                f"start at {self._roots[0]})."
            )
        if not path.is_file():
            raise PathError(f"{what} '{_printable(raw)}' is not a regular file. Name a file.")
        self._check_suffix(path, raw, what, suffixes)
        size = path.stat().st_size
        if size > max_bytes:
            raise LimitError(
                f"{what} '{_printable(raw)}' is {_fmt_size(size)}, over the server's limit of "
                f"{_fmt_size(max_bytes)}. Use a smaller file; a larger limit can be set when the "
                "server is started."
            )
        return path

    def output_file(
        self, raw: str, *, what: str, suffixes: frozenset[str], overwrite: bool
    ) -> Path:
        """A path inside a root that may be written (missing parent folders are fine)."""
        path = self.resolve(raw, what=what)
        self._check_suffix(path, raw, what, suffixes)
        if path.is_dir():
            raise PathError(
                f"{what} '{path}' is an existing folder. Name a file inside it instead."
            )
        if path.exists() and not overwrite:
            raise PathError(
                f"{what} '{path}' already exists. Pass overwrite=true to replace it, or choose "
                "another path."
            )
        if path.exists() and not path.is_file():
            raise PathError(f"{what} '{path}' exists and is not a regular file. Choose another path.")
        for parent in path.parents:
            if parent.exists():
                if not parent.is_dir():
                    raise PathError(
                        f"{what} '{path}' cannot be created because '{parent}' is a file, not a "
                        "folder. Choose another path."
                    )
                break
        return path

    def sibling(self, path: Path, suffix: str) -> Path:
        """``path`` with its suffix replaced, checked again like any other path."""
        try:
            candidate = path.with_suffix(suffix)
        except ValueError:
            raise PathError(f"Cannot derive a '{suffix}' path from '{path}'.") from None
        return self.resolve(str(candidate), what="Derived path")


def _printable(raw: str) -> str:
    """The raw value for messages: control characters escaped, long values clipped."""
    text = raw.encode("unicode_escape").decode("ascii") if any(
        ord(ch) < 32 or ord(ch) == 127 for ch in raw
    ) else raw
    return text if len(text) <= 300 else text[:299] + "…"


class OutputBatch:
    """Write several outputs of one call atomically: all of them or none, never clobbering.

    Usage::

        with OutputBatch(overwrite=False) as batch:
            tmp = batch.temp_for(dest)
            write(tmp)
            batch.commit()
    """

    def __init__(self, *, overwrite: bool) -> None:
        self._overwrite = overwrite
        self._pending: list[tuple[Path, Path]] = []
        self._temps: list[Path] = []

    def __enter__(self) -> OutputBatch:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is not None:
            self.abort()
        self._remove_temps()

    def temp_for(self, dest: Path) -> Path:
        """A fresh temporary path next to ``dest`` (same suffix); creates the parent folder."""
        parent = dest.parent
        parent.mkdir(parents=True, exist_ok=True)
        self._check_parent_unchanged(dest)
        stem = dest.stem[:100]
        while True:
            temp = parent / f".{stem}.{secrets.token_hex(4)}.tmp{dest.suffix}"
            if not os.path.lexists(temp):
                break
        self._pending.append((temp, dest))
        self._temps.append(temp)
        return temp

    @staticmethod
    def _check_parent_unchanged(dest: Path) -> None:
        # The destination was resolved (no links) when it was checked. If its folder now resolves
        # elsewhere, a link was put in its way since then: refuse rather than follow it.
        parent = dest.parent
        if _norm_parts(parent.resolve()) != _norm_parts(parent):
            raise PathError(
                f"The folder of '{dest}' changed while this call ran. Try again, or choose "
                "another path."
            )

    def _appeared(self, dest: Path) -> PathError:
        return PathError(
            f"'{dest}' already exists (it appeared while this call ran). Pass overwrite=true to "
            "replace it, or choose another path."
        )

    def commit(self) -> None:
        """Move every temp file into place. Nothing is moved if a destination is in the way."""
        pending = list(self._pending)
        for _temp, dest in pending:
            self._check_parent_unchanged(dest)
            if os.path.isdir(dest):
                raise PathError(f"'{dest}' is now a folder. Choose another path.")
            if not self._overwrite and os.path.lexists(dest):
                raise self._appeared(dest)
        created: list[Path] = []
        try:
            for temp, dest in pending:
                if self._overwrite:
                    existed = os.path.lexists(dest)
                    os.replace(temp, dest)
                    if not existed:
                        created.append(dest)
                else:
                    self._move_no_clobber(temp, dest)
                    created.append(dest)
        except BaseException:
            for dest in created:
                with contextlib.suppress(OSError):
                    os.unlink(dest)
            raise
        finally:
            self._remove_temps()
        self._pending.clear()

    def _move_no_clobber(self, temp: Path, dest: Path) -> None:
        try:
            os.link(temp, dest)
        except FileExistsError:
            raise self._appeared(dest) from None
        except OSError:
            # Hard links unsupported here (e.g. FAT, some network shares): check, then replace.
            # This leaves a tiny race window, which is the best the platform allows.
            if os.path.lexists(dest):
                raise self._appeared(dest) from None
            os.replace(temp, dest)
            return
        with contextlib.suppress(OSError):
            os.unlink(temp)

    def abort(self) -> None:
        """Delete every temp file; ignore errors."""
        self._pending.clear()
        self._remove_temps()

    def _remove_temps(self) -> None:
        for temp in self._temps:
            with contextlib.suppress(OSError):
                os.unlink(temp)
        self._temps = [t for t in self._temps if os.path.lexists(t)]
