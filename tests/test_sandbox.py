from __future__ import annotations

import os
import string
import subprocess
from pathlib import Path

import pytest

from ectype_mcp.errors import LimitError, PathError
from ectype_mcp.sandbox import (
    FINGERPRINT_SUFFIXES,
    TABLE_INPUT_SUFFIXES,
    TABLE_OUTPUT_SUFFIXES,
    OutputBatch,
    Sandbox,
)

IS_WINDOWS = os.name == "nt"
BIG = 10**9


def _write(path: Path, text: str = "a,b\n1,2\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _same(a: Path, b: Path) -> bool:
    return os.path.normcase(str(a)) == os.path.normcase(str(b.resolve()))


# -- construction ---------------------------------------------------------------------------


def test_roots_resolved_and_described(root: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    sb = Sandbox([root, other, root / "."])
    assert sb.roots == (root.resolve(), other.resolve())
    assert sb.describe_roots() == f"{root.resolve()}, {other.resolve()}"


def test_missing_root_rejected(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        Sandbox([tmp_path / "missing"])
    with pytest.raises(ValueError):
        Sandbox([])


# -- resolve: inside ------------------------------------------------------------------------


def test_relative_inside(sandbox: Sandbox, root: Path) -> None:
    assert _same(sandbox.resolve("out.csv", what="Output"), root / "out.csv")
    assert _same(sandbox.resolve("sub/dir/out.csv", what="Output"), root / "sub" / "dir" / "out.csv")
    assert _same(sandbox.resolve("sub\\..\\out.csv", what="Output"), root / "out.csv")
    assert _same(sandbox.resolve("./a/./b.csv", what="Output"), root / "a" / "b.csv")


def test_absolute_inside(sandbox: Sandbox, root: Path) -> None:
    raw = str(root.resolve() / "x" / "y.parquet")
    assert _same(sandbox.resolve(raw, what="Output"), root / "x" / "y.parquet")


def test_second_root(root: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    sb = Sandbox([root, other])
    raw = str(other / "t.csv")
    assert _same(sb.resolve(raw, what="Table"), other / "t.csv")
    # relative paths go to the first root
    assert _same(sb.resolve("t.csv", what="Table"), root / "t.csv")


def test_tilde_not_expanded(sandbox: Sandbox, root: Path) -> None:
    assert _same(sandbox.resolve("~/x.csv", what="Output"), root / "~" / "x.csv")


# -- resolve: escapes -----------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["../x.csv", "sub/../../x.csv", "..\\x.csv", "a/b/../../../x.csv"])
def test_dotdot_escape(sandbox: Sandbox, raw: str) -> None:
    with pytest.raises(PathError, match="outside the folders this server may use"):
        sandbox.resolve(raw, what="Output")


def test_absolute_outside(sandbox: Sandbox, tmp_path: Path) -> None:
    raw = str(tmp_path / "elsewhere.csv")
    with pytest.raises(PathError) as info:
        sandbox.resolve(raw, what="Output path")
    msg = str(info.value)
    assert msg.startswith(f"Output path '{raw}' is outside")
    assert sandbox.describe_roots() in msg
    assert msg.endswith("Use a path inside one of them.")


def test_prefix_trick(sandbox: Sandbox, root: Path) -> None:
    evil = root.parent / (root.name + "-evil")
    evil.mkdir()
    _write(evil / "x.csv")
    with pytest.raises(PathError, match="outside"):
        sandbox.resolve(str(evil / "x.csv"), what="Table")
    with pytest.raises(PathError, match="outside"):
        sandbox.resolve(f"../{root.name}-evil/x.csv", what="Table")


def test_root_itself_is_not_a_file(sandbox: Sandbox, root: Path) -> None:
    for raw in (".", str(root), "sub/..", ""):
        with pytest.raises(PathError):
            sandbox.resolve(raw, what="Output")


@pytest.mark.skipif(not IS_WINDOWS, reason="drive letters are Windows-only")
def test_other_drive(sandbox: Sandbox, root: Path) -> None:
    own = root.resolve().drive.upper()
    drives = [f"{d}:" for d in string.ascii_uppercase if f"{d}:" != own and os.path.exists(f"{d}:\\")]
    if not drives:
        pytest.skip("no other drive letter on this machine")
    with pytest.raises(PathError, match="outside"):
        sandbox.resolve(f"{drives[0]}\\x.csv", what="Output")


@pytest.mark.skipif(not IS_WINDOWS, reason="Windows path forms")
@pytest.mark.parametrize("raw", ["\\x.csv", "/x.csv"])
def test_rooted_without_drive(sandbox: Sandbox, raw: str) -> None:
    with pytest.raises(PathError, match="outside"):
        sandbox.resolve(raw, what="Output")


@pytest.mark.skipif(not IS_WINDOWS, reason="Windows path forms")
def test_drive_relative_refused(sandbox: Sandbox, root: Path) -> None:
    with pytest.raises(PathError, match="drive letter"):
        sandbox.resolve(f"{root.resolve().drive}x.csv", what="Output")


# -- resolve: hostile text ------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "NUL",
        "nul",
        "con.csv",
        "sub/COM1.csv",
        "sub\\lpt9.parquet",
        "AUX",
        "PRN.txt",
        "CONIN$",
        "conout$.csv",
        "COM\u00b9.csv",
        "nul .csv",
        "a/nul/b.csv",
    ],
)
def test_device_names(sandbox: Sandbox, raw: str) -> None:
    with pytest.raises(PathError, match="device name"):
        sandbox.resolve(raw, what="Output")


@pytest.mark.parametrize("raw", ["console.csv", "nullable.csv", "com10.csv", "lpt.csv", "auxiliary.csv"])
def test_device_like_names_allowed(sandbox: Sandbox, root: Path, raw: str) -> None:
    assert _same(sandbox.resolve(raw, what="Output"), root / raw)


@pytest.mark.parametrize("raw", ["out.csv:evil", "out.csv::$DATA", "sub:x/out.csv", "a/b:c"])
def test_alternate_data_streams(sandbox: Sandbox, raw: str) -> None:
    with pytest.raises(PathError, match="':'"):
        sandbox.resolve(raw, what="Output")


@pytest.mark.skipif(not IS_WINDOWS, reason="drive letters are Windows-only")
def test_ads_after_absolute_drive(sandbox: Sandbox, root: Path) -> None:
    with pytest.raises(PathError, match="':'"):
        sandbox.resolve(str(root.resolve() / "out.csv") + ":evil", what="Output")


@pytest.mark.parametrize("raw", ["out\x00.csv", "a\nb.csv", "x\x1f.csv", "x\x7f.csv"])
def test_control_characters(sandbox: Sandbox, raw: str) -> None:
    with pytest.raises(PathError, match="control character") as info:
        sandbox.resolve(raw, what="Output")
    assert "\x00" not in str(info.value)


@pytest.mark.parametrize(
    "raw",
    ["\\\\?\\C:\\x.csv", "\\\\.\\C:\\x.csv", "//?/C:/x.csv", "\\\\.\\pipe\\x", "\\??\\C:\\x.csv"],
)
def test_device_prefixes(sandbox: Sandbox, raw: str) -> None:
    with pytest.raises(PathError, match="prefixes"):
        sandbox.resolve(raw, what="Output")


@pytest.mark.parametrize("raw", ["\\\\server\\share\\x.csv", "//server/share/x.csv"])
def test_unc_refused(sandbox: Sandbox, raw: str) -> None:
    with pytest.raises(PathError, match="UNC"):
        sandbox.resolve(raw, what="Output")


@pytest.mark.parametrize("raw", ["", "   ", "\t"])
def test_empty(sandbox: Sandbox, raw: str) -> None:
    with pytest.raises(PathError):
        sandbox.resolve(raw, what="Output")


def test_too_long(sandbox: Sandbox) -> None:
    with pytest.raises(PathError, match="characters long"):
        sandbox.resolve("a/" * 2100 + "x.csv", what="Output")


@pytest.mark.parametrize("raw", ["a?.csv", "a*.csv", "a|b.csv", "a<b.csv", 'a"b.csv'])
def test_reserved_characters(sandbox: Sandbox, raw: str) -> None:
    with pytest.raises(PathError, match="Windows does not allow"):
        sandbox.resolve(raw, what="Output")


@pytest.mark.parametrize("raw", ["x.csv.", "x.csv ", "sub./x.csv", "... /x.csv", ".../x.csv"])
def test_trailing_dot_or_space(sandbox: Sandbox, raw: str) -> None:
    with pytest.raises(PathError, match="dot or a space"):
        sandbox.resolve(raw, what="Output")


def test_message_names_what_and_raw(sandbox: Sandbox) -> None:
    with pytest.raises(PathError) as info:
        sandbox.resolve("con.csv", what="The fingerprint path")
    assert "The fingerprint path 'con.csv'" in str(info.value)


# -- input_file -----------------------------------------------------------------------------


def test_input_file_ok(sandbox: Sandbox, root: Path) -> None:
    _write(root / "d" / "t.CSV")
    p = sandbox.input_file("d/t.CSV", what="Table", suffixes=TABLE_INPUT_SUFFIXES, max_bytes=BIG)
    assert _same(p, root / "d" / "t.CSV")


def test_input_file_missing(sandbox: Sandbox) -> None:
    with pytest.raises(PathError, match="does not exist"):
        sandbox.input_file("nope.csv", what="Table", suffixes=TABLE_INPUT_SUFFIXES, max_bytes=BIG)


def test_input_file_directory(sandbox: Sandbox, root: Path) -> None:
    (root / "dir.csv").mkdir()
    with pytest.raises(PathError, match="not a regular file"):
        sandbox.input_file("dir.csv", what="Table", suffixes=TABLE_INPUT_SUFFIXES, max_bytes=BIG)


def test_input_file_wrong_suffix(sandbox: Sandbox, root: Path) -> None:
    _write(root / "t.xlsx")
    with pytest.raises(PathError, match=r"\.csv") as info:
        sandbox.input_file("t.xlsx", what="Table", suffixes=TABLE_INPUT_SUFFIXES, max_bytes=BIG)
    assert ".parquet" in str(info.value)
    _write(root / "f.csv")
    with pytest.raises(PathError, match=r"\.dfp"):
        sandbox.input_file("f.csv", what="Fingerprint", suffixes=FINGERPRINT_SUFFIXES, max_bytes=BIG)


def test_input_file_size_limit(sandbox: Sandbox, root: Path) -> None:
    _write(root / "big.csv", "x" * 2048)
    sandbox.input_file("big.csv", what="Table", suffixes=TABLE_INPUT_SUFFIXES, max_bytes=2048)
    with pytest.raises(LimitError) as info:
        sandbox.input_file("big.csv", what="Table", suffixes=TABLE_INPUT_SUFFIXES, max_bytes=1024)
    msg = str(info.value)
    assert "server's limit" in msg
    assert "a larger limit can be set when the server is started" in msg
    assert "2 KB" in msg and "1 KB" in msg


def test_input_file_size_limit_in_mb(sandbox: Sandbox, root: Path) -> None:
    path = root / "big.csv"
    with open(path, "wb") as fh:
        fh.truncate(3 * 1024 * 1024)  # sparse-ish; fast
    with pytest.raises(LimitError, match=r"3 MB, over the server's limit of 2 MB"):
        sandbox.input_file(
            "big.csv", what="Table", suffixes=TABLE_INPUT_SUFFIXES, max_bytes=2 * 1024 * 1024
        )


# -- output_file ----------------------------------------------------------------------------


def test_output_file_new(sandbox: Sandbox, root: Path) -> None:
    p = sandbox.output_file(
        "new/dir/out.parquet", what="Output", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=False
    )
    assert _same(p, root / "new" / "dir" / "out.parquet")
    assert not (root / "new").exists()  # nothing created yet


def test_output_file_existing(sandbox: Sandbox, root: Path) -> None:
    _write(root / "out.csv")
    with pytest.raises(PathError, match="already exists. Pass overwrite=true"):
        sandbox.output_file("out.csv", what="Output", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=False)
    p = sandbox.output_file("out.csv", what="Output", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=True)
    assert _same(p, root / "out.csv")


def test_output_file_wrong_suffix(sandbox: Sandbox) -> None:
    with pytest.raises(PathError, match="wrong file type"):
        sandbox.output_file("out.json", what="Output", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=True)


def test_output_file_is_directory(sandbox: Sandbox, root: Path) -> None:
    (root / "d.csv").mkdir()
    for overwrite in (False, True):
        with pytest.raises(PathError, match="existing folder"):
            sandbox.output_file(
                "d.csv", what="Output", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=overwrite
            )


def test_output_file_parent_is_file(sandbox: Sandbox, root: Path) -> None:
    _write(root / "afile")
    with pytest.raises(PathError, match="is a file, not a folder"):
        sandbox.output_file(
            "afile/sub/out.csv", what="Output", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=True
        )


def test_sibling(sandbox: Sandbox, root: Path) -> None:
    out = sandbox.output_file("o/out.csv", what="Output", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=False)
    assert _same(sandbox.sibling(out, ".dfp"), root / "o" / "out.dfp")


def test_sibling_rechecked(sandbox: Sandbox, root: Path) -> None:
    with pytest.raises(PathError):
        sandbox.sibling(root.resolve() / "nul.csv", ".dfp")  # still a device name
    with pytest.raises(PathError, match="outside"):
        sandbox.sibling(root.resolve().parent / "x.csv", ".dfp")


# -- links pointing outside -----------------------------------------------------------------


def _outside_dir(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    outside.mkdir()
    _write(outside / "secret.csv")
    return outside


def _assert_link_refused(sandbox: Sandbox, link_name: str, outside: Path) -> None:
    with pytest.raises(PathError, match="outside"):
        sandbox.resolve(f"{link_name}/secret.csv", what="Table")
    with pytest.raises(PathError, match="outside"):
        sandbox.input_file(
            f"{link_name}/secret.csv", what="Table", suffixes=TABLE_INPUT_SUFFIXES, max_bytes=BIG
        )
    for overwrite in (False, True):
        with pytest.raises(PathError, match="outside"):
            sandbox.output_file(
                f"{link_name}/new.csv", what="Output", suffixes=TABLE_OUTPUT_SUFFIXES,
                overwrite=overwrite,
            )
        with pytest.raises(PathError, match="outside"):
            sandbox.output_file(
                f"{link_name}/secret.csv", what="Output", suffixes=TABLE_OUTPUT_SUFFIXES,
                overwrite=overwrite,
            )
    assert not (outside / "new.csv").exists()


def test_symlinked_dir_pointing_outside(sandbox: Sandbox, root: Path, tmp_path: Path) -> None:
    outside = _outside_dir(tmp_path)
    try:
        os.symlink(outside, root / "link", target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create symlinks here: {exc}")
    _assert_link_refused(sandbox, "link", outside)


def test_symlinked_file_pointing_outside(sandbox: Sandbox, root: Path, tmp_path: Path) -> None:
    outside = _outside_dir(tmp_path)
    try:
        os.symlink(outside / "secret.csv", root / "secret.csv")
        os.symlink(outside / "absent.csv", root / "dangling.csv")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create symlinks here: {exc}")
    with pytest.raises(PathError, match="outside"):
        sandbox.input_file("secret.csv", what="Table", suffixes=TABLE_INPUT_SUFFIXES, max_bytes=BIG)
    with pytest.raises(PathError, match="outside"):
        sandbox.output_file("secret.csv", what="Out", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=True)
    with pytest.raises(PathError, match="outside"):
        sandbox.output_file(
            "dangling.csv", what="Out", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=True
        )


def _make_junction(link: Path, target: Path) -> None:
    if not IS_WINDOWS:
        pytest.skip("junctions are Windows-only")
    proc = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0 or not link.exists():
        pytest.skip(f"cannot create a junction: {proc.stdout} {proc.stderr}")


def test_junction_pointing_outside(sandbox: Sandbox, root: Path, tmp_path: Path) -> None:
    outside = _outside_dir(tmp_path)
    _make_junction(root / "junc", outside)
    _assert_link_refused(sandbox, "junc", outside)


def test_link_pointing_inside_is_fine(sandbox: Sandbox, root: Path) -> None:
    target = root / "real"
    _write(target / "t.csv")
    try:
        if IS_WINDOWS:
            _make_junction(root / "alias", target)
        else:
            os.symlink(target, root / "alias", target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"cannot create links here: {exc}")
    p = sandbox.input_file("alias/t.csv", what="Table", suffixes=TABLE_INPUT_SUFFIXES, max_bytes=BIG)
    assert _same(p, target / "t.csv")


# -- OutputBatch ----------------------------------------------------------------------------


def _leftovers(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.rglob("*.tmp*"))


def test_batch_commit_moves_files(sandbox: Sandbox, root: Path) -> None:
    a = sandbox.output_file("o/a.csv", what="Out", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=False)
    b = sandbox.sibling(a, ".dfp")
    with OutputBatch(overwrite=False) as batch:
        ta = batch.temp_for(a)
        tb = batch.temp_for(b)
        assert ta.parent == a.parent and ta.suffix == ".csv" and ta != a
        assert tb.suffix == ".dfp"
        assert ta.name.startswith(".a.") and ".tmp" in ta.name
        ta.write_text("rows")
        tb.write_bytes(b"fp")
        batch.commit()
    assert a.read_text() == "rows"
    assert b.read_bytes() == b"fp"
    assert _leftovers(root) == []


def test_batch_temp_names_unique(root: Path) -> None:
    dest = root / "x.csv"
    with OutputBatch(overwrite=False) as batch:
        temps = {batch.temp_for(dest) for _ in range(20)}
    assert len(temps) == 20


def test_batch_exception_leaves_nothing(sandbox: Sandbox, root: Path) -> None:
    a = sandbox.output_file("o/a.csv", what="Out", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=False)
    b = sandbox.output_file("o/b.csv", what="Out", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=False)
    with pytest.raises(RuntimeError, match="boom"), OutputBatch(overwrite=False) as batch:
        batch.temp_for(a).write_text("1")
        batch.temp_for(b).write_text("2")
        raise RuntimeError("boom")
    assert not a.exists() and not b.exists()
    assert _leftovers(root) == []


def test_batch_without_commit_leaves_nothing(root: Path) -> None:
    dest = root / "x.csv"
    with OutputBatch(overwrite=False) as batch:
        batch.temp_for(dest).write_text("1")
    assert not dest.exists()
    assert _leftovers(root) == []


def test_batch_abort(root: Path) -> None:
    batch = OutputBatch(overwrite=False)
    t = batch.temp_for(root / "x.csv")
    t.write_text("1")
    batch.abort()
    assert not t.exists()
    batch.abort()  # idempotent


def test_batch_no_clobber_when_destination_appears(sandbox: Sandbox, root: Path) -> None:
    a = sandbox.output_file("a.csv", what="Out", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=False)
    b = sandbox.output_file("b.csv", what="Out", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=False)
    with pytest.raises(PathError, match="already exists"), OutputBatch(overwrite=False) as batch:
        batch.temp_for(a).write_text("new a")
        batch.temp_for(b).write_text("new b")
        b.write_text("someone else's")  # appears between output_file() and commit()
        batch.commit()
    assert b.read_text() == "someone else's"
    assert not a.exists()  # nothing was moved
    assert _leftovers(root) == []


def test_batch_no_clobber_race_inside_move(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A destination created after the pre-check is still not replaced, and earlier moves undo."""
    a, b = root / "a.csv", root / "b.csv"
    real_link = os.link

    def racing_link(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst).name == "b.csv":
            b.write_text("racer")
        real_link(src, dst)

    monkeypatch.setattr(os, "link", racing_link)
    with pytest.raises(PathError, match="already exists"), OutputBatch(overwrite=False) as batch:
        batch.temp_for(a).write_text("A")
        batch.temp_for(b).write_text("B")
        batch.commit()
    assert b.read_text() == "racer"
    assert not a.exists()  # rolled back
    assert _leftovers(root) == []


def test_batch_fallback_without_hard_links(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_links(src: object, dst: object) -> None:
        raise OSError("hard links not supported")

    monkeypatch.setattr(os, "link", no_links)
    dest = root / "x.csv"
    with OutputBatch(overwrite=False) as batch:
        batch.temp_for(dest).write_text("v")
        batch.commit()
    assert dest.read_text() == "v"
    assert _leftovers(root) == []


def test_batch_failure_midway_removes_created(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = root / "a.csv", root / "b.csv"
    real_link = os.link

    def failing_link(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst).name == "b.csv":
            raise PermissionError("disk says no")
        real_link(src, dst)

    def failing_replace(src: object, dst: object) -> None:
        raise PermissionError("disk says no")

    monkeypatch.setattr(os, "link", failing_link)
    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(PermissionError), OutputBatch(overwrite=False) as batch:
        batch.temp_for(a).write_text("A")
        batch.temp_for(b).write_text("B")
        batch.commit()
    assert not a.exists() and not b.exists()
    assert _leftovers(root) == []


def test_batch_overwrite_replaces(sandbox: Sandbox, root: Path) -> None:
    _write(root / "out.csv", "old")
    dest = sandbox.output_file("out.csv", what="Out", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=True)
    with OutputBatch(overwrite=True) as batch:
        batch.temp_for(dest).write_text("new")
        batch.commit()
    assert dest.read_text() == "new"
    assert _leftovers(root) == []


def test_batch_without_overwrite_refuses_existing(root: Path) -> None:
    dest = _write(root / "out.csv", "old")
    with pytest.raises(PathError), OutputBatch(overwrite=False) as batch:
        batch.temp_for(dest).write_text("new")
        batch.commit()
    assert dest.read_text() == "old"
    assert _leftovers(root) == []


def test_batch_refuses_link_swapped_into_parent(
    sandbox: Sandbox, root: Path, tmp_path: Path
) -> None:
    """A folder replaced by a link to the outside after the check is not written through."""
    outside = _outside_dir(tmp_path)
    dest = sandbox.output_file("d/out.csv", what="Out", suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=False)
    if IS_WINDOWS:
        _make_junction(root / "d", outside)
    else:
        try:
            os.symlink(outside, root / "d", target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"cannot create symlinks here: {exc}")
    with pytest.raises(PathError, match="changed"), OutputBatch(overwrite=False) as batch:
        batch.temp_for(dest)
    assert sorted(p.name for p in outside.iterdir()) == ["secret.csv"]
