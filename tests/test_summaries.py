"""Summaries are small and never leak a real cell value.

A fabricated table plants distinctive values (a frequent label, a distinctive minimum, names,
e-mails, weekday names behind a computed column, an entity group, a weekly date pattern); no
summary of its fitted fingerprint, of a validation against it or of a drift report may contain
any of them. Authored fingerprints keep their expressions and spec.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest

from ectype_mcp import engine, summaries
from ectype_mcp.summaries import mask_literals

os.environ.setdefault("POLARS_MAX_THREADS", "4")

M = "<value>"


# ---------------------------------------------------------------------------------------------
# mask_literals
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("expression", "expected"), [
    ("quantity >= 1", f"quantity >= {M}"),
    ("lookup(weekday(day), 1, 'Mon', 2, 'Tue')", f"lookup(weekday(day), {M}, {M}, {M}, {M})"),
    ("abs(revenue - quantity * unit_price) <= 0.01",
     f"abs(revenue - quantity * unit_price) <= {M}"),
    ("x > -5", f"x > {M}"),
    ("x - 5 > y", f"x - {M} > y"),
    ("x-5>y", f"x-{M}>y"),
    ("(-2.5 * x) + -.5", f"({M} * x) + {M}"),
    ("x <= 1e-3 or x >= 2.5E+10", f"x <= {M} or x >= {M}"),
    ("col_17 >= 3 and col2x < 4", f"col_17 >= {M} and col2x < {M}"),
    ("city in ['Oslo', \"Bergen\", 'O\\'Brien']", f"city in [{M}, {M}, {M}]"),
    ("code in [1, -2, 3.5]", f"code in [{M}, {M}, {M}]"),
    ("`weird name 2` > 10", f"`weird name 2` > {M}"),
    ("`a``b 3` == 'x``y'", f"`a``b 3` == {M}"),
    ("`it's 4` + `5` == 9", f"`it's 4` + `5` == {M}"),
    ("not is_null(email) implies year(day) >= 2020",
     f"not is_null(email) implies year(day) >= {M}"),
    ("step(amount, 'small', 1000, 'medium', 50000, 'large')",
     f"step(amount, {M}, {M}, {M}, {M}, {M})"),
    ("fiscal_year(d, 7) == 2024", f"fiscal_year(d, {M}) == {M}"),
    ("date_diff_days(b, a) >= 1", f"date_diff_days(b, a) >= {M}"),
    ("x == 'unterminated", f"x == {M}"),
    ("flag == true and y is_null", "flag == true and y is_null"),
    ("", ""),
])
def test_mask_literals(expression: str, expected: str) -> None:
    assert mask_literals(expression) == expected


def test_mask_literals_never_keeps_a_digit_outside_names() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = rng.integers(0, 10_000, 2)
        text = f"col_{a} * {b}.{a} >= -{b}e-{a % 9} or `name {a}` in ['{b}', {a}]"
        masked = mask_literals(text)
        stripped = masked.replace(f"col_{a}", "").replace(f"`name {a}`", "")
        assert not any(ch.isdigit() for ch in stripped), (text, masked)


# ---------------------------------------------------------------------------------------------
# a fitted fingerprint of a table with planted values
# ---------------------------------------------------------------------------------------------

PLANTED = ["ZQXSECRET", "7351.25", "7351", "Monday", "Tuesday", "Customer 0", "Example",
           "@mail.test", "client0", "TIERZQ", "Atlantis"]


def planted_table(n: int = 2000, seed: int = 4, extra_label: str | None = None) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    k = 40
    tiers = np.array([f"TIERZQ{i}" for i in range(4)])[rng.integers(0, 4, k)]
    who = rng.integers(0, k, n)
    monday = np.datetime64("2022-01-03") + 7 * rng.integers(0, 150, n).astype("timedelta64[D]")
    opened = monday + rng.choice(5, n, p=[0.3, 0.2, 0.2, 0.2, 0.1]).astype("timedelta64[D]")
    closed = opened + rng.integers(0, 12, n).astype("timedelta64[D]")
    price = np.round(rng.gamma(3.0, 8.0, n), 2) + 7351.25
    price[0] = 7351.25                                  # a distinctive minimum
    labels = ["ZQXSECRET", "web", "phone"] + ([extra_label] if extra_label else [])
    probs = [0.5, 0.3, 0.2] if not extra_label else [0.4, 0.2, 0.2, 0.2]
    city = rng.choice(["Atlantis", "Lemuria"] + [f"Town{i}" for i in range(60)], n,
                      p=[0.45, 0.45] + [0.1 / 60] * 60)
    female = rng.integers(0, 40, n)
    male = rng.integers(0, 40, n)
    return pl.DataFrame({
        "order_code": [f"ORD-{i:06d}" for i in range(n)],
        "customer_name": [f"Customer {i:03d} Example" for i in who],
        "email": [f"client{i:03d}@mail.test" for i in who],
        "tier": tiers[who],
        "channel": rng.choice(labels, n, p=probs),
        "city": city,
        "quantity": rng.poisson(2, n) + 1,
        "unit_price": price,
        "opened": pl.Series(opened),
        "closed": pl.Series(closed),
        "female": female,
        "male": male,
        "residents": female + male,
    }).with_columns(pl.col("opened").dt.strftime("%A").alias("weekday"))


@pytest.fixture(scope="module")
def real() -> pl.DataFrame:
    return planted_table()


@pytest.fixture(scope="module")
def fitted(real: pl.DataFrame) -> engine.Fingerprint:
    fp = engine.profile(real, name="planted",
                        constraints=["unit_price >= 7351.25", "channel != 'ZQXSECRET' or "
                                     "quantity >= 1"])
    assert "ZQXSECRET" in json.dumps(fp.manifest.model_dump(mode="json"))  # it is stored
    return fp


def _assert_clean(text: str) -> None:
    leaked = [p for p in PLANTED if p in text]
    assert not leaked, leaked


def test_describe_and_inspect_fitted_leak_nothing(fitted: engine.Fingerprint) -> None:
    info = summaries.inspect(fitted)
    described = summaries.describe(fitted, mask=True)
    for model in (info, described):
        _assert_clean(model.model_dump_json())
    assert info.origin == "fitted" and info.spec is None
    assert info.rules == [f"user_1: unit_price >= {M}",
                          f"user_2: channel != {M} or quantity >= {M}"]
    t = info.table
    assert set(t.personal_columns) >= {"customer_name", "email"}
    assert t.identifier_columns == ["order_code"]
    rel = t.relationships
    assert any(r.startswith(f"weekday = lookup(weekday(opened), {M}") for r in rel), rel
    assert "opened: weekly pattern of dates" in rel
    assert "residents = female + male" in rel
    assert any("(one value per key)" in r for r in rel), rel
    assert any(w.endswith("rare categories pooled") and w.startswith("city:")
               for w in t.warnings), t.warnings
    assert all(len(x) <= 20 for x in [t.suggested_rules]) and len(t.relationships) <= 30
    by_name = {c.name: c for c in t.columns}
    assert by_name["unit_price"].dtype == "Float64"
    assert by_name["unit_price"].type == "continuous"
    assert by_name["channel"].distinct == 3


def test_unmasked_describe_shows_literals(fitted: engine.Fingerprint) -> None:
    """The mask is what keeps values out (the engine does store them)."""
    raw = summaries.describe(fitted, mask=False).model_dump_json()
    assert "Monday" in raw


def test_validation_and_drift_of_fitted_leak_nothing(fitted: engine.Fingerprint,
                                                     real: pl.DataFrame) -> None:
    synthetic, _ = engine.generate(fitted, rows=1500, seed=1)
    report = engine.validate(fitted, synthetic, holdout=real.tail(600))
    vs = summaries.summarize_validation(report)
    _assert_clean(vs.model_dump_json())
    # validating the real table itself (a user may do that)
    vr = summaries.summarize_validation(engine.validate(fitted, real.head(800)))
    _assert_clean(vr.model_dump_json())

    other = engine.profile(planted_table(n=1500, seed=8, extra_label="ZQXNEWLABEL"),
                           name="planted")
    drift = summaries.summarize_drift(engine.compare(fitted, other))
    text = drift.model_dump_json()
    _assert_clean(text)
    assert "ZQXNEWLABEL" not in text
    assert drift.verdict == "drift"
    assert "category set of channel changed: 1 added, 0 removed" in drift.schema_changes


# ---------------------------------------------------------------------------------------------
# authored fingerprints keep their expressions and spec
# ---------------------------------------------------------------------------------------------


def _spec(n_labels: int = 3) -> dict[str, Any]:
    probs = {f"label_{i}": 1.0 / n_labels for i in range(n_labels)}
    return {
        "name": "authored",
        "columns": [
            {"name": "id", "type": "identifier", "kind": "int_sequence"},
            {"name": "amount", "type": "numeric", "dist": "gamma", "shape": 2, "scale": 30,
             "decimals": 2},
            {"name": "kind", "type": "categorical", "probs": probs},
            {"name": "day", "type": "datetime", "start": "2024-01-01", "end": "2024-12-31"},
        ],
        "constraints": ["amount >= 0.5"],
        "derived": {"fee": "lookup(kind, 'label_0', 1.5, 'label_1', 2.5, 3.5) * amount"},
        "build": {"n_reference": 500},
    }


def test_authored_keeps_expressions_and_spec() -> None:
    fp = engine.author(_spec())
    info = summaries.inspect(fp)
    assert info.origin == "authored"
    assert info.rules == ["user_1: amount >= 0.5"]
    assert "fee = lookup(kind, 'label_0', 1.5, 'label_1', 2.5, 3.5) * amount" in \
        info.table.relationships
    assert info.spec is not None and info.spec_note is None
    assert info.spec["derived"][0]["column"] == "fee"
    assert len(info.fingerprint_hash) == 12


def test_authored_large_spec_is_replaced_by_a_note() -> None:
    fp = engine.author(_spec(n_labels=400))
    info = summaries.inspect(fp)
    assert info.spec is None
    assert info.spec_note is not None and "6,000" in info.spec_note
    assert len(json.dumps(engine.authored_spec(fp), separators=(",", ":"))) > 6000


def test_many_columns_are_capped() -> None:
    spec = {"name": "wide", "build": {"n_reference": 300},
            "columns": [{"name": f"c{i}", "type": "numeric", "dist": "uniform", "lo": 0,
                         "hi": 1} for i in range(70)]}
    info = summaries.inspect(engine.author(spec))
    assert len(info.table.columns) == 60
    assert info.table.columns_omitted == 10
    assert info.table.column_count == 70


# ---------------------------------------------------------------------------------------------
# caps and schema-change rendering (duck-typed reports: shapes are pinned by the contract test)
# ---------------------------------------------------------------------------------------------


def _result(i: int, passed: bool = False) -> SimpleNamespace:
    return SimpleNamespace(id=f"univariate.tail:col{i}", passed=passed, ratio=1.0 + i)


def _section(n: int, failed: int, notes: list[str]) -> SimpleNamespace:
    results = [_result(i, passed=i >= failed) for i in range(n)]
    return SimpleNamespace(n=n, n_passed=n - failed, results=results, notes=notes)


def test_validation_summary_caps() -> None:
    long = "x" * 1000
    structural = [SimpleNamespace(name=f"check{i}", passed=False, message=long + "\nline2")
                  for i in range(8)]
    structural.append(SimpleNamespace(
        name="sums", passed=False,
        message="1 of 1 sum(s) do not hold on every row; the worst (100 = a + b) holds on "
                "50.00% of 10 rows"))
    constraints = [SimpleNamespace(id=f"r{i}", severity="hard", passed=False, violations=3,
                                   error=None) for i in range(9)]
    sealed = _section(40, 30, [f"note {i}" for i in range(9)])
    report = SimpleNamespace(
        structural=structural, constraints=constraints, hard_violations=constraints,
        sealed=sealed, sealed_failures=sealed.results[:30], calibration=_section(10, 2, []),
        holdout=_section(12, 4, ["holdout note"]), passed=False, header={"n_rows": 77})
    s = summaries.summarize_validation(report)  # type: ignore[arg-type]
    assert s.rows == 77 and not s.passed
    assert s.structure.startswith("0/9 checks ok: check0")
    assert s.rules.startswith("0/9 hard rules hold on every row; broken: r0, r1")
    assert s.sealed == "10/40 targets passed; 30 failed beyond sampling noise"
    assert s.calibration == "8/10 targets passed (optimizer evidence only)"
    assert s.holdout == "8/12 targets passed on real holdout rows"
    assert len(s.failure_reasons) == 5
    assert all(len(r) <= 300 and "\n" not in r for r in s.failure_reasons)
    assert len(s.worst_targets) == 5 and all(w.endswith("(sealed)") for w in s.worst_targets)
    assert s.worst_targets[0] == "univariate.tail:col29 d/tol=30.00 (sealed)"
    assert len(s.notes) == 5


def test_sum_reason_masks_a_constant() -> None:
    sums = SimpleNamespace(name="sums", passed=False,
                           message="1 of 1 sum(s) do not hold on every row; the worst "
                                   "(100 = a + b) holds on 50.00% of 10 rows")
    report = SimpleNamespace(structural=[sums], constraints=[], hard_violations=[],
                             sealed=_section(1, 0, []), sealed_failures=[],
                             calibration=_section(1, 0, []), holdout=None, passed=False,
                             header={"n_rows": 10})
    s = summaries.summarize_validation(report)  # type: ignore[arg-type]
    assert s.failure_reasons == [f"structural: sums: 1 of 1 sum(s) do not hold on every row; "
                                 f"the worst ({M} = a + b) holds on 50.00% of 10 rows"]


def _drift(schema: dict[str, Any], *, drifted: bool, errors: int = 0) -> SimpleNamespace:
    columns = [{"column": f"col{i}", "score": 10.0 - i, "n_drifted": 1 + i % 2,
                "schema": ["categories"] if i == 0 else []} for i in range(9)]
    pairs = [{"columns": [f"a{i}", f"b{i}"], "score": 2.11, "n_drifted": 1} for i in range(9)]
    return SimpleNamespace(
        drifted=drifted, inconclusive=bool(errors), errors=[{}] * errors,
        drifted_targets=[object()] * (7 if drifted else 0), targets=[object()] * 50,
        schema=schema, policy_warnings=[f"warning {i}" for i in range(12)],
        column_ranking=lambda: columns, pair_ranking=lambda: pairs)


def test_drift_summary_caps_and_schema_changes() -> None:
    schema = {
        "added": ["new_col"], "removed": ["old_col"],
        "type_changes": {"z": {"a": "continuous", "b": "categorical"}},
        "role_changes": {"z": {"a": "feature", "b": "pseudonym"}},
        "category_changes": {f"cat{i:02d}": {"added": ["SECRETLABEL_A", "SECRETLABEL_B"],
                                             "removed": ["SECRETLABEL_C"]} for i in range(30)},
        "notes": ["note"], "pseudonymised": [],
    }
    s = summaries.summarize_drift(_drift(schema, drifted=True))  # type: ignore[arg-type]
    assert s.verdict == "drift" and s.targets_drifted == 7 and s.targets_compared == 50
    assert s.schema_changes[:4] == ["added column new_col", "removed column old_col",
                                    "type of z: continuous -> categorical",
                                    "role of z: feature -> pseudonym"]
    assert s.schema_changes[4] == "category set of cat00 changed: 2 added, 1 removed"
    assert len(s.schema_changes) == 20
    assert "SECRETLABEL" not in s.model_dump_json()
    assert len(s.top_columns) == 5 and len(s.top_pairs) == 5 and len(s.warnings) == 10
    assert s.top_columns[0] == "col0 score=10 (1 target) [schema: categories]"
    assert s.top_columns[1] == "col1 score=9 (2 targets)"
    assert s.top_pairs[0] == "a0 x b0 score=2.11 (1 target)"


def test_drift_verdicts() -> None:
    empty = {"added": [], "removed": [], "type_changes": {}, "role_changes": {},
             "category_changes": {}, "notes": [], "pseudonymised": []}
    none = summaries.summarize_drift(_drift(empty, drifted=False))  # type: ignore[arg-type]
    assert none.verdict == "no_drift"
    unsure = summaries.summarize_drift(_drift(empty, drifted=False, errors=2))  # type: ignore[arg-type]
    assert unsure.verdict == "inconclusive"
    assert "2 matched target(s) could not be compared" in unsure.warnings
