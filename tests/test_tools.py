"""The seven tools, driven in process with the official MCP client: tool list, success paths,
error paths with readable messages, path confinement for every path argument, limits,
atomic writes, result size caps and determinism."""

from __future__ import annotations

import json
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import anyio  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pytest  # noqa: E402
from mcp import Client  # noqa: E402
from mcp.types import CallToolResult  # noqa: E402

from ectype_mcp import engine  # noqa: E402
from ectype_mcp.config import Limits, Settings  # noqa: E402
from ectype_mcp.server import build_server  # noqa: E402
from ectype_mcp.tools import EXAMPLE_SPEC  # noqa: E402

TOOLS = {"create_table_from_spec", "profile_table", "generate_rows", "validate_rows",
         "compare_fingerprints", "describe_table", "inspect_fingerprint"}
READ_ONLY = {"validate_rows", "compare_fingerprints", "describe_table", "inspect_fingerprint"}

SMALL: dict[str, Any] = {
    "name": "small",
    "columns": [
        {"name": "id", "type": "identifier"},
        {"name": "x", "type": "numeric", "dist": "normal", "mean": 10, "sd": 2},
        {"name": "plan", "type": "categorical", "probs": {"free": 0.7, "pro": 0.3}},
        {"name": "active", "type": "boolean", "p": 0.6},
        {"name": "day", "type": "datetime", "start": "2024-01-01", "end": "2024-03-31"},
    ],
}

# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def text_of(result: CallToolResult) -> str:
    return "".join(getattr(b, "text", "") for b in result.content)


def call(settings: Settings, tool: str, args: dict[str, Any]) -> CallToolResult:
    async def go() -> CallToolResult:
        async with Client(build_server(settings)) as client:
            return await client.call_tool(tool, args)

    return anyio.run(go)


def ok(settings: Settings, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    result = call(settings, tool, args)
    text = text_of(result)
    assert not result.is_error, f"{tool} failed: {text}"
    assert isinstance(result.structured_content, dict)
    assert json.loads(text) == result.structured_content
    assert len(text) <= settings.limits.max_result_chars
    return result.structured_content


def fail(settings: Settings, tool: str, args: dict[str, Any]) -> str:
    result = call(settings, tool, args)
    text = text_of(result)
    assert result.is_error, f"{tool} should have failed: {text[:300]}"
    message = text.removeprefix(f"Error executing tool {tool}:").strip()
    # a readable message, not the SDK's bare "Error executing tool x" for an internal error
    assert len(message) > 25, text
    assert "Traceback" not in text
    return text


def leftovers(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.rglob("*.tmp*"))


def real_frame(n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    cities = [f"Town{i}" for i in range(12)]
    qty = rng.integers(1, 10, n)
    price = np.round(rng.lognormal(3.0, 0.5, n), 2)
    return pl.DataFrame({
        "order_id": np.arange(1, n + 1),
        "qty": qty,
        "price": price,
        "colour": rng.choice(["red", "green", "blue"], n, p=[0.5, 0.3, 0.2]),
        "city": rng.choice(cities, n),
        "note": rng.choice(["a", "b"], n),
    })


@dataclass
class World:
    root: Path
    outside: Path
    settings: Settings

    def with_limits(self, **kw: int) -> Settings:
        return Settings(roots=self.settings.roots, limits=Limits(**kw))


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    base = tmp_path_factory.mktemp("tools")
    root = base / "root"
    outside = base / "outside"
    root.mkdir()
    outside.mkdir()
    settings = Settings(roots=(root.resolve(),))
    real = real_frame(1600, seed=0)
    real.head(800).write_csv(root / "real.csv")
    real.tail(800).write_csv(root / "holdout.csv")
    created = ok(settings, "create_table_from_spec",
                 {"spec": SMALL, "output_path": "small.csv", "rows": 600, "seed": 1})
    assert Path(created["fingerprint_path"]) == (root / "small.dfp").resolve()
    (root / "spec.json").write_text(json.dumps(SMALL), encoding="utf-8")
    # real files outside the root, so "does not exist" is never the reason for a refusal
    shutil.copy(root / "real.csv", outside / "x.csv")
    shutil.copy(root / "small.dfp", outside / "x.dfp")
    shutil.copy(root / "spec.json", outside / "x.json")
    shutil.copy(root / "real.csv", base / "x.csv")
    shutil.copy(root / "small.dfp", base / "x.dfp")
    shutil.copy(root / "spec.json", base / "x.json")
    return World(root=root.resolve(), outside=outside.resolve(), settings=settings)


# ---------------------------------------------------------------------------------------------
# the tool list
# ---------------------------------------------------------------------------------------------


def _titles(schema: Any, where: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key in ("properties", "$defs", "definitions", "patternProperties") and \
                    isinstance(value, dict):
                for name, sub in value.items():  # names may be anything, even "title"
                    found += _titles(sub, f"{where}/{key}/{name}")
            elif key == "title" and isinstance(value, str):
                found.append(where or "/")
            else:
                found += _titles(value, f"{where}/{key}")
    elif isinstance(schema, list):
        for i, v in enumerate(schema):
            found += _titles(v, f"{where}/{i}")
    return found


def test_tool_list(world: World) -> None:
    async def go() -> Any:
        async with Client(build_server(world.settings)) as client:
            return await client.list_tools(), client.instructions

    listed, instructions = anyio.run(go)
    tools = {t.name: t for t in listed.tools}
    assert set(tools) == TOOLS and len(listed.tools) == 7
    assert instructions and str(world.root) in instructions
    for name, tool in tools.items():
        a = tool.annotations
        assert a is not None
        assert a.open_world_hint is False, name
        if name in READ_ONLY:
            assert a.read_only_hint is True, name
        else:
            assert a.read_only_hint is False, name
            assert a.destructive_hint is True, name
            assert a.idempotent_hint is True, name
        assert tool.output_schema is not None and tool.output_schema.get("type") == "object", name
        assert tool.description and len(tool.description) > 80
        assert _titles(tool.input_schema) == [], (name, _titles(tool.input_schema))
        # optional arguments are plain types, never "X or null"
        for prop, sub in tool.input_schema.get("properties", {}).items():
            assert {"type": "null"} not in sub.get("anyOf", []), (name, prop)
    create = tools["create_table_from_spec"].input_schema
    assert create["properties"]["spec"]["properties"]["columns"]["items"]["properties"]["type"][
        "enum"] == ["numeric", "categorical", "boolean", "datetime", "identifier"]
    assert set(create["required"]) == {"output_path"}


def test_example_spec_succeeds_and_every_check_passes(world: World) -> None:
    out = ok(world.settings, "create_table_from_spec",
             {"spec": EXAMPLE_SPEC, "output_path": "example/orders.csv", "rows": 3000, "seed": 0})
    assert out["validation"]["passed"] is True
    bad = [c for c in out["checks"] if not c["ok"]]
    assert bad == []
    assert out["spec_status"] == "matches"
    assert "All" in out["summary"] and "checks match the spec" in out["summary"]
    assert [c["name"] for c in out["columns"]][-1] == "total"


# ---------------------------------------------------------------------------------------------
# success paths
# ---------------------------------------------------------------------------------------------


def test_create_inline_and_from_spec_path(world: World) -> None:
    out = ok(world.settings, "create_table_from_spec",
             {"spec": SMALL, "output_path": "made/inline.parquet", "rows": 400, "seed": 3,
              "fingerprint_path": "made/fps/inline-fp.dfp"})
    assert out["rows"] == 400 and out["seed"] == 3
    assert out["output_path"] == str(world.root / "made" / "inline.parquet")
    assert out["fingerprint_path"] == str(world.root / "made" / "fps" / "inline-fp.dfp")
    assert Path(out["output_path"]).is_file() and Path(out["fingerprint_path"]).is_file()
    assert [c["name"] for c in out["columns"]] == ["id", "x", "plan", "active", "day"]
    assert out["columns_omitted"] == 0
    assert out["spec_status"] in ("matches", "differs", "rules_shifted")
    assert out["summary"].startswith(f"Wrote 400 rows to {out['output_path']}")
    assert pl.read_parquet(out["output_path"]).height == 400

    from_file = ok(world.settings, "create_table_from_spec",
                   {"spec_path": "spec.json", "output_path": "made/from_file.csv", "rows": 600,
                    "seed": 1})
    assert from_file["fingerprint_path"] == str(world.root / "made" / "from_file.dfp")
    # the same spec and seed as the fixture's inline call: the same rows
    assert (Path(from_file["output_path"]).read_bytes()
            == (world.root / "small.csv").read_bytes())


def test_generate_validate_inspect_authored(world: World) -> None:
    gen = ok(world.settings, "generate_rows",
             {"fingerprint_path": "small.dfp", "output_path": "gen/more.csv", "rows": 700,
              "seed": 9})
    assert gen["origin"] == "authored" and gen["rows"] == 700
    assert gen["spec_status"] is not None and gen["checks"]
    assert gen["fingerprint_path"] == str(world.root / "small.dfp")
    val = ok(world.settings, "validate_rows",
             {"fingerprint_path": "small.dfp", "table_path": "gen/more.csv"})
    assert val["validation"]["passed"] is True and val["holdout_path"] is None
    assert val["validation"]["rows"] == 700
    info = ok(world.settings, "inspect_fingerprint", {"fingerprint_path": "small.dfp"})
    fp = info["fingerprint"]
    assert fp["origin"] == "authored" and fp["name"] == "small"
    assert fp["spec"] is not None and [c["name"] for c in fp["spec"]["columns"]][:2] == ["id", "x"]
    # the stored spec can be sent back as it is
    again = ok(world.settings, "create_table_from_spec",
               {"spec": fp["spec"], "output_path": "gen/again.csv", "rows": 600, "seed": 1})
    assert Path(again["output_path"]).read_bytes() == (world.root / "small.csv").read_bytes()


@pytest.mark.parametrize("joint", ["gaussian_copula", "chain_copula"])
def test_profile_generate_validate_fitted(world: World, joint: str) -> None:
    prof = ok(world.settings, "profile_table", {
        "table_path": "real.csv", "fingerprint_path": f"fitted/{joint}.dfp",
        "constraints": ["qty >= 1"], "derived": {"total": "round(qty * price, 2)"},
        "exclude_columns": ["note"], "personal_columns": ["city"], "joint": joint})
    assert prof["fingerprint_path"] == str(world.root / "fitted" / f"{joint}.dfp")
    assert Path(prof["fingerprint_path"]).is_file()
    table = prof["table"]
    assert table["rows"] == 800
    assert table["excluded_columns"] == ["note"]
    assert "city" in table["personal_columns"]
    assert any(r.startswith("total = ") for r in table["relationships"])
    assert "calibration" in prof["targets"] and "sealed" in prof["targets"]

    gen = ok(world.settings, "generate_rows",
             {"fingerprint_path": prof["fingerprint_path"], "output_path": f"fitted/{joint}.csv",
              "rows": 500})
    assert gen["origin"] == "fitted" and gen["spec_status"] is None and gen["checks"] == []
    assert "fitted to real data" in gen["summary"]
    names = [c["name"] for c in gen["columns"]]
    assert "note" not in names and "total" in names
    made = pl.read_csv(gen["output_path"])
    assert (made["qty"] >= 1).all()
    real_cities = set(pl.read_csv(world.root / "real.csv")["city"])
    assert not (set(made["city"].cast(pl.String)) & real_cities)

    val = ok(world.settings, "validate_rows",
             {"fingerprint_path": prof["fingerprint_path"], "table_path": gen["output_path"],
              "holdout_path": "holdout.csv", "sensitivity": "lenient"})
    assert val["holdout_path"] == str(world.root / "holdout.csv")
    assert val["validation"]["holdout"] is not None
    info = ok(world.settings, "inspect_fingerprint",
              {"fingerprint_path": prof["fingerprint_path"]})
    assert info["fingerprint"]["origin"] == "fitted" and info["fingerprint"]["spec"] is None
    assert info["fingerprint"]["joint_model"] == joint


def test_profile_default_fingerprint_path_and_describe(world: World) -> None:
    shutil.copy(world.root / "real.csv", world.root / "copy.csv")
    prof = ok(world.settings, "profile_table", {"table_path": "copy.csv"})
    assert prof["fingerprint_path"] == str(world.root / "copy.dfp")
    desc = ok(world.settings, "describe_table", {"table_path": "real.csv"})
    assert desc["table_path"] == str(world.root / "real.csv")
    assert desc["table"]["rows"] == 800 and desc["table"]["column_count"] == 6
    assert {c["name"] for c in desc["table"]["columns"]} == {
        "order_id", "qty", "price", "colour", "city", "note"}
    assert not list(world.root.glob("real.dfp"))  # describe writes nothing


def test_compare_fingerprints_drift(world: World) -> None:
    def spec(a: float) -> dict[str, Any]:
        return {"columns": [{"name": "x", "type": "numeric", "mean": 0, "sd": 1},
                            {"name": "c", "type": "categorical",
                             "probs": {"a": a, "b": round(1 - a, 2)}}]}

    ok(world.settings, "create_table_from_spec",
       {"spec": spec(0.5), "output_path": "drift/a.csv", "rows": 200})
    ok(world.settings, "create_table_from_spec",
       {"spec": spec(0.8), "output_path": "drift/b.csv", "rows": 200})
    drift = ok(world.settings, "compare_fingerprints",
               {"reference_path": "drift/a.dfp", "candidate_path": "drift/b.dfp"})
    assert drift["drift"]["verdict"] == "drift"
    assert drift["drift"]["targets_drifted"] > 0
    assert any(t.startswith("c ") for t in drift["drift"]["top_columns"])
    same = ok(world.settings, "compare_fingerprints",
              {"reference_path": "drift/a.dfp", "candidate_path": "drift/a.dfp"})
    assert same["drift"]["verdict"] == "no_drift" and same["drift"]["targets_drifted"] == 0


def test_validate_csv_with_number_like_labels(world: World) -> None:
    spec = {"columns": [{"name": "code", "type": "categorical",
                         "probs": {"001": 0.5, "010": 0.3, "100": 0.2}},
                        {"name": "x", "type": "numeric", "mean": 0, "sd": 1}]}
    out = ok(world.settings, "create_table_from_spec",
             {"spec": spec, "output_path": "labels/codes.csv", "rows": 1000})
    assert out["validation"]["passed"] is True
    assert "001" in Path(out["output_path"]).read_text(encoding="utf-8")
    val = ok(world.settings, "validate_rows",
             {"fingerprint_path": out["fingerprint_path"], "table_path": out["output_path"]})
    assert val["validation"]["passed"] is True, val["validation"]


# ---------------------------------------------------------------------------------------------
# error paths
# ---------------------------------------------------------------------------------------------


def test_spec_argument_errors(world: World) -> None:
    s = world.settings
    both = fail(s, "create_table_from_spec",
                {"spec": SMALL, "spec_path": "spec.json", "output_path": "err/a.csv"})
    assert "exactly one of spec" in both
    neither = fail(s, "create_table_from_spec", {"output_path": "err/a.csv"})
    assert "exactly one of spec" in neither
    (world.root / "spec.txt").write_text(json.dumps(SMALL), encoding="utf-8")
    txt = fail(s, "create_table_from_spec", {"spec_path": "spec.txt", "output_path": "err/a.csv"})
    assert "wrong file type" in txt and ".json" in txt
    (world.root / "broken.json").write_text('{"columns": [', encoding="utf-8")
    bad = fail(s, "create_table_from_spec",
               {"spec_path": "broken.json", "output_path": "err/a.csv"})
    assert "not valid UTF-8 JSON" in bad and "spec_path" in bad
    missing = fail(s, "create_table_from_spec",
                   {"spec_path": "nope.json", "output_path": "err/a.csv"})
    assert "does not exist" in missing
    spec_err = fail(s, "create_table_from_spec",
                    {"spec": {"columns": [{"name": "n", "type": "integer"}]},
                     "output_path": "err/a.csv"})
    assert "column 'n'" in spec_err and "Int64" in spec_err
    assert not (world.root / "err").exists()


def test_output_exists_and_overwrite(world: World) -> None:
    s = world.settings
    ok(s, "create_table_from_spec", {"spec": SMALL, "output_path": "ow/t.csv", "rows": 50})
    text = fail(s, "create_table_from_spec", {"spec": SMALL, "output_path": "ow/t.csv",
                                              "rows": 60})
    assert "already exists" in text and "overwrite" in text
    assert pl.read_csv(world.root / "ow" / "t.csv").height == 50
    # the fingerprint alone in the way is refused too, and the table is not written
    (world.root / "ow" / "t.csv").unlink()
    text = fail(s, "create_table_from_spec", {"spec": SMALL, "output_path": "ow/t.csv",
                                              "rows": 60})
    assert "already exists" in text and "t.dfp" in text
    assert not (world.root / "ow" / "t.csv").exists()
    ok(s, "create_table_from_spec", {"spec": SMALL, "output_path": "ow/t.csv", "rows": 60,
                                     "overwrite": True})
    assert pl.read_csv(world.root / "ow" / "t.csv").height == 60
    text = fail(s, "generate_rows", {"fingerprint_path": "ow/t.dfp", "output_path": "ow/t.csv"})
    assert "already exists" in text
    ok(s, "generate_rows", {"fingerprint_path": "ow/t.dfp", "output_path": "ow/t.csv",
                            "rows": 70, "overwrite": True})
    assert pl.read_csv(world.root / "ow" / "t.csv").height == 70
    text = fail(s, "profile_table", {"table_path": "real.csv", "fingerprint_path": "ow/t.dfp"})
    assert "already exists" in text
    assert leftovers(world.root / "ow") == []


@pytest.mark.parametrize(("tool", "args"), [
    ("create_table_from_spec", {"spec": SMALL, "output_path": "err/t.xlsx"}),
    ("create_table_from_spec", {"spec": SMALL, "output_path": "err/t.csv",
                                "fingerprint_path": "err/t.json"}),
    ("generate_rows", {"fingerprint_path": "small.dfp", "output_path": "err/t.xlsx"}),
    ("generate_rows", {"fingerprint_path": "small.csv", "output_path": "err/t.csv"}),
    ("profile_table", {"table_path": "small.dfp"}),
    ("profile_table", {"table_path": "real.csv", "fingerprint_path": "err/t.pkl"}),
    ("describe_table", {"table_path": "spec.txt"}),
    ("validate_rows", {"fingerprint_path": "small.dfp", "table_path": "small.dfp"}),
    ("inspect_fingerprint", {"fingerprint_path": "small.csv"}),
])
def test_wrong_suffix(world: World, tool: str, args: dict[str, Any]) -> None:
    (world.root / "spec.txt").write_text("{}", encoding="utf-8")
    text = fail(world.settings, tool, args)
    assert "wrong file type" in text
    assert not (world.root / "err").exists()


# every path argument of every tool, with the other arguments valid
PATH_ARGS: list[tuple[str, dict[str, Any], str, str]] = [
    ("create_table_from_spec", {"spec": SMALL, "output_path": "esc/c.csv"}, "output_path", ".csv"),
    ("create_table_from_spec", {"spec": SMALL, "output_path": "esc/c.csv"},
     "fingerprint_path", ".dfp"),
    ("create_table_from_spec", {"output_path": "esc/c.csv"}, "spec_path", ".json"),
    ("profile_table", {"table_path": "real.csv", "fingerprint_path": "esc/p.dfp"},
     "table_path", ".csv"),
    ("profile_table", {"table_path": "real.csv"}, "fingerprint_path", ".dfp"),
    ("generate_rows", {"fingerprint_path": "small.dfp", "output_path": "esc/g.csv"},
     "fingerprint_path", ".dfp"),
    ("generate_rows", {"fingerprint_path": "small.dfp"}, "output_path", ".csv"),
    ("validate_rows", {"fingerprint_path": "small.dfp", "table_path": "small.csv"},
     "fingerprint_path", ".dfp"),
    ("validate_rows", {"fingerprint_path": "small.dfp", "table_path": "small.csv"},
     "table_path", ".csv"),
    ("validate_rows", {"fingerprint_path": "small.dfp", "table_path": "small.csv"},
     "holdout_path", ".csv"),
    ("compare_fingerprints", {"reference_path": "small.dfp", "candidate_path": "small.dfp"},
     "reference_path", ".dfp"),
    ("compare_fingerprints", {"reference_path": "small.dfp", "candidate_path": "small.dfp"},
     "candidate_path", ".dfp"),
    ("describe_table", {}, "table_path", ".csv"),
    ("inspect_fingerprint", {}, "fingerprint_path", ".dfp"),
]


@pytest.mark.parametrize("escape", ["dotdot", "dotdot_sub", "absolute"])
@pytest.mark.parametrize(("tool", "args", "arg", "suffix"), PATH_ARGS,
                         ids=[f"{t}-{a}" for t, _, a, _ in PATH_ARGS])
def test_path_escape(world: World, tool: str, args: dict[str, Any], arg: str, suffix: str,
                     escape: str) -> None:
    base = world.outside.parent
    value = {"dotdot": f"../x{suffix}",
             "dotdot_sub": f"sub/../../outside/x{suffix}",
             "absolute": str(world.outside / f"x{suffix}")}[escape]
    before = sorted(p.name for p in base.iterdir()) + sorted(
        p.name for p in world.outside.iterdir())
    text = fail(world.settings, tool, {**args, arg: value})
    assert "outside the folders this server may use" in text, text
    assert arg in text
    after = sorted(p.name for p in base.iterdir()) + sorted(p.name for p in world.outside.iterdir())
    assert after == before
    assert not (world.root / "esc").exists()


def test_limits_rows_and_cells(world: World) -> None:
    rows = world.with_limits(max_rows=100)
    text = fail(rows, "create_table_from_spec",
                {"spec": SMALL, "output_path": "lim/a.csv", "rows": 101})
    assert "rows=101 is over this server's limit of 100 rows" in text
    text = fail(rows, "generate_rows",
                {"fingerprint_path": "small.dfp", "output_path": "lim/a.csv", "rows": 101})
    assert "limit of 100 rows" in text
    ok(rows, "create_table_from_spec", {"spec": SMALL, "output_path": "lim/ok.csv", "rows": 100})
    cells = world.with_limits(max_cells=1000)  # SMALL has 5 columns
    text = fail(cells, "create_table_from_spec",
                {"spec": SMALL, "output_path": "lim/b.csv", "rows": 201})
    assert "201 rows x 5 columns" in text and "1,000 cells" in text and "at most 200 rows" in text
    text = fail(cells, "generate_rows",
                {"fingerprint_path": "small.dfp", "output_path": "lim/b.csv", "rows": 201})
    assert "at most 200 rows" in text
    assert not (world.root / "lim" / "a.csv").exists()
    assert not (world.root / "lim" / "b.csv").exists()
    assert not (world.root / "lim" / "b.dfp").exists()


def test_limits_file_sizes(world: World) -> None:
    small_input = world.with_limits(max_input_bytes=100)
    for tool, args in [
        ("describe_table", {"table_path": "real.csv"}),
        ("profile_table", {"table_path": "real.csv", "fingerprint_path": "lim2/p.dfp"}),
        ("validate_rows", {"fingerprint_path": "small.dfp", "table_path": "small.csv"}),
    ]:
        text = fail(small_input, tool, args)
        assert "over the server's limit of" in text, text
    small_fp = world.with_limits(max_fingerprint_bytes=100)
    for tool, args in [
        ("inspect_fingerprint", {"fingerprint_path": "small.dfp"}),
        ("generate_rows", {"fingerprint_path": "small.dfp", "output_path": "lim2/g.csv"}),
        ("validate_rows", {"fingerprint_path": "small.dfp", "table_path": "small.csv"}),
        ("compare_fingerprints", {"reference_path": "small.dfp", "candidate_path": "small.dfp"}),
    ]:
        text = fail(small_fp, tool, args)
        assert "fingerprint_path" in text or "reference_path" in text
        assert "over the server's limit of" in text, text
    small_spec = world.with_limits(max_spec_bytes=100)
    text = fail(small_spec, "create_table_from_spec",
                {"spec_path": "spec.json", "output_path": "lim2/s.csv"})
    assert "over the server's limit of" in text
    text = fail(small_spec, "create_table_from_spec",
                {"spec": SMALL, "output_path": "lim2/s.csv"})
    assert "this server accepts specs up to 100" in text
    assert not (world.root / "lim2").exists()


def test_corrupted_fingerprint(world: World) -> None:
    bad = world.root / "bad.dfp"
    bad.write_bytes(random.Random(0).randbytes(4000))
    (world.root / "empty.dfp").write_bytes(b"")
    for name in ("bad.dfp", "empty.dfp"):
        for tool, args in [
            ("inspect_fingerprint", {"fingerprint_path": name}),
            ("generate_rows", {"fingerprint_path": name, "output_path": "corrupt/g.csv"}),
            ("validate_rows", {"fingerprint_path": name, "table_path": "small.csv"}),
            ("compare_fingerprints", {"reference_path": "small.dfp", "candidate_path": name}),
        ]:
            text = fail(world.settings, tool, args)
            assert "fingerprint" in text.lower(), text
            assert "re-create" in text, text
    assert not (world.root / "corrupt").exists()


def test_infeasible_rule(world: World) -> None:
    spec = {"columns": [{"name": "x", "type": "numeric", "mean": 0, "sd": 1}],
            "constraints": ["x > 100"]}
    text = fail(world.settings, "create_table_from_spec",
                {"spec": spec, "output_path": "infeasible/a.csv", "rows": 200})
    assert "rule" in text.lower()
    assert not (world.root / "infeasible").exists() or not any(
        (world.root / "infeasible").iterdir())


def test_bad_rule_and_derived_expressions(world: World) -> None:
    spec = {"columns": [{"name": "x", "type": "numeric", "mean": 0, "sd": 1}],
            "constraints": ["y > 1"]}
    text = fail(world.settings, "create_table_from_spec",
                {"spec": spec, "output_path": "expr/a.csv", "rows": 50})
    assert "y" in text
    spec = {"columns": [{"name": "x", "type": "numeric", "mean": 0, "sd": 1}],
            "derived": {"z": "frobnicate(x)"}}
    text = fail(world.settings, "create_table_from_spec",
                {"spec": spec, "output_path": "expr/a.csv", "rows": 50})
    assert "frobnicate" in text
    text = fail(world.settings, "profile_table",
                {"table_path": "real.csv", "fingerprint_path": "expr/p.dfp",
                 "constraints": ["nope >= 1"]})
    assert "nope" in text
    assert not (world.root / "expr").exists()


def test_override_errors(world: World) -> None:
    for arg in ("exclude_columns", "personal_columns"):
        text = fail(world.settings, "profile_table",
                    {"table_path": "real.csv", "fingerprint_path": "ov/p.dfp", arg: ["nope"]})
        assert f"{arg}: the table has no column 'nope'" in text
        assert "qty" in text  # the column names are listed
    text = fail(world.settings, "profile_table",
                {"table_path": "real.csv", "fingerprint_path": "ov/p.dfp",
                 "exclude_columns": ["city"], "personal_columns": ["city"]})
    assert "both exclude_columns and personal_columns" in text
    assert not (world.root / "ov").exists()


def test_argument_schema_errors(world: World) -> None:
    for args in ({"spec": SMALL, "output_path": "arg/a.csv", "rows": 0},
                 {"spec": SMALL, "output_path": "arg/a.csv", "seed": -1},
                 {"spec": SMALL, "output_path": "arg/a.csv", "rows": "many"}):
        result = call(world.settings, "create_table_from_spec", args)
        assert result.is_error
    result = call(world.settings, "profile_table", {"table_path": "real.csv", "policy": "research"})
    assert result.is_error
    assert not (world.root / "arg").exists() and not (world.root / "real.dfp").exists()


# ---------------------------------------------------------------------------------------------
# atomicity
# ---------------------------------------------------------------------------------------------


def _nothing_written(folder: Path) -> None:
    files = [p.name for p in folder.rglob("*") if p.is_file()] if folder.exists() else []
    assert files == [], files


def test_failed_calls_leave_no_files(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    s = world.settings
    folder = world.root / "atomic"
    # a spec error after the output path was accepted
    fail(s, "create_table_from_spec",
         {"spec": {"columns": [{"name": "x", "type": "numeric", "dist": "lognormal", "mean": 1,
                                "sd": 1}]}, "output_path": "atomic/a.csv"})
    _nothing_written(folder)
    # an infeasible rule
    fail(s, "create_table_from_spec",
         {"spec": {"columns": [{"name": "x", "type": "numeric", "mean": 0, "sd": 1}],
                   "constraints": ["x > 50"]}, "output_path": "atomic/a.csv", "rows": 100})
    _nothing_written(folder)
    # over a limit
    fail(world.with_limits(max_rows=10), "create_table_from_spec",
         {"spec": SMALL, "output_path": "atomic/a.csv", "rows": 11})
    fail(world.with_limits(max_cells=10), "generate_rows",
         {"fingerprint_path": "small.dfp", "output_path": "atomic/g.csv", "rows": 11})
    _nothing_written(folder)

    # a failure while writing the second output: the first is not left behind, and an existing
    # file is kept as it was when overwrite is true
    def boom(*_: Any, **__: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(engine, "save_fingerprint", boom)
    result = call(s, "create_table_from_spec",
                  {"spec": SMALL, "output_path": "atomic/a.csv", "rows": 50})
    assert result.is_error
    _nothing_written(folder)
    folder.mkdir(exist_ok=True)
    (folder / "keep.csv").write_text("old\n", encoding="utf-8")
    result = call(s, "create_table_from_spec",
                  {"spec": SMALL, "output_path": "atomic/keep.csv", "rows": 50,
                   "overwrite": True})
    assert result.is_error
    assert (folder / "keep.csv").read_text(encoding="utf-8") == "old\n"
    assert sorted(p.name for p in folder.iterdir()) == ["keep.csv"]
    assert leftovers(world.root) == []


# ---------------------------------------------------------------------------------------------
# size caps
# ---------------------------------------------------------------------------------------------


def test_wide_spec_and_table_stay_under_the_cap(world: World) -> None:
    s = world.settings
    wide = {"columns": [{"name": f"measurement_column_{i:03d}", "type": "numeric",
                         "mean": i, "sd": 1 + i % 7} for i in range(200)]}
    created = ok(s, "create_table_from_spec",
                 {"spec": wide, "output_path": "wide/w.csv", "rows": 100})
    assert len(created["columns"]) == 60 and created["columns_omitted"] == 140
    assert created["checks_omitted"] > 0 and len(created["checks"]) <= 40
    gen = ok(s, "generate_rows", {"fingerprint_path": "wide/w.dfp", "output_path": "wide/g.csv",
                                  "rows": 100})
    assert gen["columns_omitted"] == 140
    info = ok(s, "inspect_fingerprint", {"fingerprint_path": "wide/w.dfp"})
    assert info["fingerprint"]["table"]["columns_omitted"] == 140
    assert info["fingerprint"]["spec"] is None and "over the" in info["fingerprint"]["spec_note"]

    rng = np.random.default_rng(0)
    frame = pl.DataFrame({f"real_measurement_{i:03d}": rng.normal(i, 1, 300).round(3)
                          for i in range(200)})
    frame.write_csv(world.root / "wide" / "table.csv")
    desc = ok(s, "describe_table", {"table_path": "wide/table.csv"})
    assert desc["table"]["column_count"] == 200
    assert len(desc["table"]["columns"]) == 60 and desc["table"]["columns_omitted"] == 140
    prof = ok(s, "profile_table", {"table_path": "wide/table.csv"})
    assert prof["table"]["columns_omitted"] == 140
    val = ok(s, "validate_rows", {"fingerprint_path": prof["fingerprint_path"],
                                  "table_path": "wide/table.csv"})
    assert len(val["validation"]["worst_targets"]) <= 5


# ---------------------------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_determinism(world: World, suffix: str) -> None:
    s = world.settings
    path = world.root / "det" / f"t{suffix}"
    args = {"spec": EXAMPLE_SPEC, "output_path": f"det/t{suffix}", "rows": 500, "seed": 11,
            "overwrite": True}
    ok(s, "create_table_from_spec", args)
    first = path.read_bytes()
    first_fp = engine.load_fingerprint(path.with_suffix(".dfp")).manifest.model_dump(mode="json")
    ok(s, "create_table_from_spec", args)
    assert path.read_bytes() == first
    # the .dfp is the same except for the engine's creation timestamp (known: the engine
    # stamps provenance.created_at, so the fingerprint file is not byte-identical)
    again_fp = engine.load_fingerprint(path.with_suffix(".dfp")).manifest.model_dump(mode="json")
    first_fp["provenance"].pop("created_at")
    again_fp["provenance"].pop("created_at")
    assert again_fp == first_fp
    ok(s, "create_table_from_spec", {**args, "seed": 12})
    assert path.read_bytes() != first

    gen = {"fingerprint_path": f"det/t{suffix}".replace(suffix, ".dfp"),
           "output_path": f"det/g{suffix}", "rows": 400, "seed": 5, "overwrite": True}
    ok(s, "generate_rows", gen)
    g1 = (world.root / "det" / f"g{suffix}").read_bytes()
    ok(s, "generate_rows", gen)
    assert (world.root / "det" / f"g{suffix}").read_bytes() == g1
    ok(s, "generate_rows", {**gen, "seed": 6})
    assert (world.root / "det" / f"g{suffix}").read_bytes() != g1
