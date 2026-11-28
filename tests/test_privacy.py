"""No real cell value reaches a tool result or an error message.

A fabricated, real-looking table plants distinctive values (names, e-mail addresses at a
distinctive domain, phone numbers, a frequent label, a distinctive minimum, weekday names behind
a computed column). Every tool that reads it, or a fingerprint fitted to it, is called through
the MCP client, and no planted value may appear anywhere in the result text or structured
content. Tables that fail to parse, with a planted value in the broken cell, must not echo it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import anyio  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pytest  # noqa: E402
from mcp import Client  # noqa: E402
from mcp.types import CallToolResult  # noqa: E402

from ectype_mcp.config import Settings  # noqa: E402
from ectype_mcp.server import build_server  # noqa: E402

FIRST = ["Zebulon", "Philippa", "Octavian", "Hermione", "Leopold", "Clementine"]
LAST = ["Quarrington", "Featherstonehaugh", "Wolfenbarger", "Pemberton-Vasquez"]
DOMAIN = "planted-mail.example"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PLANTED = [*FIRST, *LAST, "Zebulon Quarrington", f"@{DOMAIN}", DOMAIN, "planted-mail",
           "ZQXSECRET", "ZQXNEWLABEL", "7351", "+44 20", "Vexmoor", "Glimmerdale", *WEEKDAYS]


def planted_table(n: int, seed: int, new_label: str | None = None) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    first = rng.choice(FIRST, n)
    last = rng.choice(LAST, n)
    who = rng.integers(0, 600, n)
    day = np.datetime64("2023-01-02") + rng.integers(0, 365, n).astype("timedelta64[D]")
    amount = np.round(rng.gamma(2.0, 40.0, n), 2) + 7351.25
    amount[0] = 7351.25                                  # the distinctive minimum
    labels = ["ZQXSECRET", "standard", "express"]
    channel = rng.choice(labels, n, p=[0.4, 0.4, 0.2])
    if new_label is not None:
        channel = np.where(channel == "ZQXSECRET", new_label, channel)
    return pl.DataFrame({
        "customer": [f"{a} {b}" for a, b in zip(first, last)],
        "email": [f"{a.lower()}.{b.lower()}{i}@{DOMAIN}" for a, b, i in zip(first, last, who)],
        "phone": [f"+44 20 {100 + i % 500:03d} {1000 + (i * 37) % 6000:04d}" for i in who],
        "town": rng.choice(["Vexmoor", "Glimmerdale", "Ashbury", "Nethercott"], n),
        "channel": channel,
        "amount": amount,
        "quantity": rng.poisson(2, n) + 1,
        "day": pl.Series(day),
    }).with_columns(pl.col("day").dt.strftime("%A").alias("weekday"))


def _text(result: CallToolResult) -> str:
    return "".join(getattr(b, "text", "") for b in result.content)


def _leaks(text: str) -> list[str]:
    low = text.lower()
    return [p for p in PLANTED if p.lower() in low]


def _assert_clean(result: CallToolResult, what: str) -> None:
    text = _text(result)
    structured = json.dumps(result.structured_content or {}, ensure_ascii=False)
    leaked = _leaks(text) + _leaks(structured)
    assert not leaked, (what, leaked, text[:2000])


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, CallToolResult]:
    root = (tmp_path_factory.mktemp("privacy") / "root")
    root.mkdir()
    root = root.resolve()
    real = planted_table(3000, seed=1)
    real.write_csv(root / "customers.csv")
    real.tail(1000).write_csv(root / "holdout.csv")
    real.head(1500).write_parquet(root / "half_a.parquet")
    planted_table(1500, seed=2, new_label="ZQXNEWLABEL").write_parquet(root / "half_b.parquet")
    assert (real["channel"] == "ZQXSECRET").sum() >= 30
    settings = Settings(roots=(root,))
    calls: list[tuple[str, str, dict[str, Any]]] = [
        ("describe", "describe_table", {"table_path": "customers.csv"}),
        ("profile", "profile_table", {
            "table_path": "customers.csv", "fingerprint_path": "customers.dfp",
            "constraints": ["amount >= 7351.25", "channel != 'ZQXSECRET' or quantity >= 1"],
            "derived": {"big": "amount > 7351.25 + 100"}}),
        ("profile_chain", "profile_table", {
            "table_path": "customers.csv", "fingerprint_path": "chain.dfp",
            "joint": "chain_copula", "personal_columns": ["town"], "policy": "strict"}),
        ("generate", "generate_rows", {"fingerprint_path": "customers.dfp",
                                       "output_path": "synthetic.csv", "rows": 2000}),
        ("validate_synthetic", "validate_rows", {"fingerprint_path": "customers.dfp",
                                                 "table_path": "synthetic.csv",
                                                 "holdout_path": "holdout.csv"}),
        ("validate_real", "validate_rows", {"fingerprint_path": "customers.dfp",
                                            "table_path": "customers.csv",
                                            "sensitivity": "strict"}),
        ("validate_real_holdout", "validate_rows", {"fingerprint_path": "customers.dfp",
                                                    "table_path": "customers.csv",
                                                    "holdout_path": "customers.csv"}),
        ("profile_a", "profile_table", {"table_path": "half_a.parquet"}),
        ("profile_b", "profile_table", {"table_path": "half_b.parquet"}),
        ("compare", "compare_fingerprints", {"reference_path": "half_a.dfp",
                                             "candidate_path": "half_b.dfp"}),
        ("inspect", "inspect_fingerprint", {"fingerprint_path": "customers.dfp"}),
        ("inspect_chain", "inspect_fingerprint", {"fingerprint_path": "chain.dfp"}),
        ("generate_chain", "generate_rows", {"fingerprint_path": "chain.dfp",
                                             "output_path": "chain.parquet", "rows": 1000}),
    ]

    async def go() -> dict[str, CallToolResult]:
        out: dict[str, CallToolResult] = {}
        async with Client(build_server(settings)) as client:
            for key, tool, args in calls:
                out[key] = await client.call_tool(tool, args)
        return out

    found = anyio.run(go)
    for key, result in found.items():
        assert not result.is_error, (key, _text(result))
    return found


@pytest.mark.parametrize("key", [
    "describe", "profile", "profile_chain", "generate", "validate_synthetic", "validate_real",
    "validate_real_holdout", "profile_a", "profile_b", "compare", "inspect", "inspect_chain",
    "generate_chain",
])
def test_no_planted_value_in_results(results: dict[str, CallToolResult], key: str) -> None:
    _assert_clean(results[key], key)


def test_the_results_still_say_something_useful(results: dict[str, CallToolResult]) -> None:
    described = results["describe"].structured_content
    assert described is not None
    table = described["table"]
    assert table["rows"] == 3000
    assert "customer" in table["personal_columns"]
    # near-unique contact columns are left out by the engine; either way no real value is kept
    assert {"email", "phone"} <= set(table["personal_columns"]) | set(table["excluded_columns"])
    rel = table["relationships"]
    assert any(r.startswith("weekday = ") for r in rel), rel
    drift = results["compare"].structured_content
    assert drift is not None and drift["drift"]["verdict"] == "drift"
    assert any("category set of channel changed" in c for c in drift["drift"]["schema_changes"])
    inspected = results["inspect"].structured_content
    assert inspected is not None
    assert inspected["fingerprint"]["origin"] == "fitted"
    assert inspected["fingerprint"]["rules"] and all(
        "<value>" in r for r in inspected["fingerprint"]["rules"])
    chain = results["inspect_chain"].structured_content
    assert chain is not None and "town" in chain["fingerprint"]["table"]["personal_columns"]


def test_generated_rows_hold_no_real_personal_values(
        results: dict[str, CallToolResult]) -> None:
    out = results["generate"].structured_content
    assert out is not None
    made = pl.read_csv(out["output_path"])
    assert "customer" in made.columns
    text = made.select(c for c in ("customer", "email", "phone") if c in made.columns).write_csv()
    assert not [p for p in [*FIRST, *LAST, DOMAIN] if p.lower() in text.lower()]


# ---------------------------------------------------------------------------------------------
# tables that fail to read
# ---------------------------------------------------------------------------------------------

SECRET_CELL = "Zebulon Quarrington ZQXSECRET 7351.25 zebulon@planted-mail.example"


def _broken_files(root: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    # a number column whose 300th cell is text: past the parser's type inference, so it fails
    lines = ["n,m"] + [f"{i},{i * 2}" for i in range(300)] + [f"301,{SECRET_CELL}"]
    files["typed_csv"] = root / "typed.csv"
    files["typed_csv"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    # an unterminated quote and ragged rows
    files["ragged_csv"] = root / "ragged.csv"
    files["ragged_csv"].write_text(
        "a,b\n1,2\n" + f'3,"{SECRET_CELL},4,5,6\n7,8,9,10\n', encoding="utf-8")
    # not UTF-8, with the secret beside the bad bytes
    files["latin_csv"] = root / "latin.csv"
    files["latin_csv"].write_bytes(b"a,b\n1," + SECRET_CELL.encode() + b"\xff\xfe\x00\n")
    # a parquet file that is really text
    files["text_parquet"] = root / "fake.parquet"
    files["text_parquet"].write_text(f"customer\n{SECRET_CELL}\n", encoding="utf-8")
    # broken JSON and NDJSON
    files["json"] = root / "broken.json"
    files["json"].write_text(f'[{{"customer": "{SECRET_CELL}", "n": ', encoding="utf-8")
    files["ndjson"] = root / "broken.ndjson"
    files["ndjson"].write_text(f'{{"customer": "{SECRET_CELL}"}}\n{{"customer": {SECRET_CELL}}}\n',
                               encoding="utf-8")
    files["arrow"] = root / "fake.arrow"
    files["arrow"].write_text(SECRET_CELL, encoding="utf-8")
    return files


def test_unreadable_tables_do_not_echo_cells(tmp_path: Path) -> None:
    root = (tmp_path / "root")
    root.mkdir()
    root = root.resolve()
    files = _broken_files(root)
    # a valid fingerprint to validate the broken tables against: n is a whole number
    pl.DataFrame({"n": list(range(400)), "m": [i * 2 for i in range(400)]}).write_csv(
        root / "good.csv")
    settings = Settings(roots=(root,))

    async def go() -> list[tuple[str, CallToolResult]]:
        out: list[tuple[str, CallToolResult]] = []
        async with Client(build_server(settings)) as client:
            made = await client.call_tool("profile_table", {"table_path": "good.csv"})
            assert not made.is_error, _text(made)
            for key, path in files.items():
                name = path.name
                out.append((f"describe {key}",
                            await client.call_tool("describe_table", {"table_path": name})))
                out.append((f"profile {key}", await client.call_tool(
                    "profile_table", {"table_path": name, "fingerprint_path": f"{key}.dfp"})))
                out.append((f"validate {key}", await client.call_tool(
                    "validate_rows", {"fingerprint_path": "good.dfp", "table_path": name})))
                out.append((f"holdout {key}", await client.call_tool(
                    "validate_rows", {"fingerprint_path": "good.dfp", "table_path": "good.csv",
                                      "holdout_path": name})))
        return out

    errors = 0
    for what, result in anyio.run(go):
        _assert_clean(result, what)
        if result.is_error:
            errors += 1
            assert "Could not read" in _text(result) or "withheld" in _text(result), (
                what, _text(result))
    # every file above is broken for every reader except, possibly, the ragged CSV
    assert errors >= 4 * (len(files) - 1)
    assert not [p.name for p in root.rglob("*.tmp*")]
