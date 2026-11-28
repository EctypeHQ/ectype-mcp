"""The spec module: parsing with actionable messages, derived-type inference, and the
requested-versus-achieved checks measured on generated rows."""

from __future__ import annotations

import os
import re
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import polars as pl  # noqa: E402
import pytest  # noqa: E402

from ectype_mcp import engine  # noqa: E402
from ectype_mcp.config import Limits  # noqa: E402
from ectype_mcp.errors import SpecError  # noqa: E402
from ectype_mcp.spec import (  # noqa: E402
    ParsedSpec,
    SpecCheck,
    infer_derived_type,
    parse_spec,
    rule_columns,
    spec_checks,
    spec_status,
)

LIMITS = Limits()


def parse(obj: Any, limits: Limits = LIMITS) -> ParsedSpec:
    return parse_spec(obj, limits=limits, default_name="t")


def error(obj: Any, limits: Limits = LIMITS) -> str:
    with pytest.raises(SpecError) as info:
        parse(obj, limits)
    text = str(info.value)
    # one message, one sentence of problem (plus at most one hint)
    assert text.startswith("Spec error in "), text
    assert text.count("Spec error") == 1, text
    assert text.count("Hint:") <= 1, text
    return text


def one(**column: Any) -> dict[str, Any]:
    return {"columns": [column]}


def rows(parsed: ParsedSpec, n: int = 4000, seed: int = 0) -> pl.DataFrame:
    fp = engine.author(parsed.engine_spec)
    df, _ = engine.generate(fp, rows=n, seed=seed)
    return df


def by_item(checks: list[SpecCheck]) -> dict[str, SpecCheck]:
    return {c.item: c for c in checks}


# ---------------------------------------------------------------------------------------------
# parse_spec: accepted forms
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("column", "dist", "params"), [
    ({"dist": "normal", "mean": 5, "sd": 2}, "normal", {"mu": 5, "sigma": 2}),
    ({"mean": 5, "sd": 2}, "normal", {"mu": 5, "sigma": 2}),  # normal is the default
    ({"dist": "normal", "mu": 5, "std": 2}, "normal", {"mu": 5, "sigma": 2}),
    ({"dist": "lognormal", "mu": 3.4, "sigma": 0.5}, "lognormal",
     {"mu": 3.4, "sigma": 0.5, "shift": 0.0}),
    ({"dist": "lognormal", "mu": 1, "sigma": 0.5, "shift": 10}, "lognormal",
     {"mu": 1, "sigma": 0.5, "shift": 10}),
    ({"dist": "gamma", "shape": 2, "scale": 3}, "gamma", {"a": 2, "scale": 3, "loc": 0.0}),
    ({"dist": "gamma", "a": 2, "scale": 3, "loc": 1}, "gamma", {"a": 2, "scale": 3, "loc": 1}),
    ({"dist": "beta", "a": 2, "b": 5}, "beta", {"a": 2, "b": 5, "lo": 0.0, "hi": 1.0}),
    ({"dist": "beta", "a": 2, "b": 5, "lo": 10, "hi": 20}, "beta",
     {"a": 2, "b": 5, "lo": 10, "hi": 20}),
    ({"dist": "uniform", "lo": 1, "hi": 9}, "uniform", {"lo": 1, "hi": 9}),
    ({"dist": "uniform", "low": 1, "high": 9}, "uniform", {"lo": 1, "hi": 9}),
    ({"dist": "poisson", "mean": 3}, "poisson", {"lam": 3}),
    ({"dist": "poisson", "lam": 3}, "poisson", {"lam": 3}),
    ({"dist": "poisson", "lambda": 3}, "poisson", {"lam": 3}),
    ({"dist": "negbinom", "mean": 4, "r": 2}, "negbinom", {"mu": 4, "r": 2, "shift": 0.0}),
    ({"dist": "negbinom", "mu": 4, "r": 2, "shift": 1}, "negbinom", {"mu": 4, "r": 2, "shift": 1}),
    # the CLI's params object, with and without engine spellings
    ({"dist": "normal", "params": {"mu": 5, "sigma": 2}}, "normal", {"mu": 5, "sigma": 2}),
    ({"dist": "gamma", "params": {"shape": 2, "scale": 3}}, "gamma",
     {"a": 2, "scale": 3, "loc": 0.0}),
    ({"dist": "uniform", "params": {"low": 0, "high": 1}}, "uniform", {"lo": 0, "hi": 1}),
    ({"dist": "poisson", "params": {"lam": 2}}, "poisson", {"lam": 2}),
])
def test_every_dist_and_alias(column: dict[str, Any], dist: str, params: dict[str, float]) -> None:
    parsed = parse(one(name="x", type="numeric", **column))
    col = parsed.columns[0]
    assert col.dist == dist
    assert col.params == params
    engine_col = parsed.engine_spec["columns"][0]
    assert engine_col["dist"] == dist and engine_col["params"] == params


def test_every_column_type_with_defaults_and_extras() -> None:
    spec = {
        "name": "people",
        "description": "a made-up table",
        "columns": [
            {"name": "id", "type": "identifier"},
            {"name": "key", "type": "identifier", "kind": "uuid4"},
            {"name": "seq", "type": "identifier", "kind": "int_sequence", "start_value": 1000},
            {"name": "age", "type": "numeric", "dist": "normal", "mean": 40, "sd": 10,
             "decimals": 0, "dtype": "Int64", "missing": 0.1},
            {"name": "plan", "type": "categorical", "probs": {"free": 0.6, "pro": 0.4}},
            {"name": "active", "type": "boolean", "p": 0.8},
            {"name": "joined", "type": "datetime", "start": "2023-01-01", "end": "2023-12-31"},
            {"name": "seen", "type": "datetime", "start": "2023-01-01T00:00:00",
             "end": "2023-01-02T00:00:00"},
        ],
        "missing": {"plan": 0.05, "joined": 0.2},
        "build": {"policy": "standard", "n_reference": 5000},
    }
    parsed = parse(spec)
    assert parsed.name == "people"
    cols = {c.name: c for c in parsed.columns}
    assert cols["id"].kind == "int_sequence"
    assert cols["key"].kind == "uuid4"
    assert cols["age"].missing == 0.1 and cols["age"].decimals == 0 and cols["age"].dtype == "Int64"
    assert cols["plan"].missing == 0.05 and cols["joined"].missing == 0.2
    assert cols["active"].p == 0.8
    es = parsed.engine_spec
    ecols = {c["name"]: c for c in es["columns"]}
    assert ecols["seq"]["start_value"] == 1000
    assert "start_value" not in ecols["id"]
    assert ecols["plan"]["missing"] == 0.05
    assert "missing" not in ecols["active"]
    assert es["description"] == "a made-up table"
    assert es["build"] == {"policy": "standard", "n_reference": 5000}
    assert parse({"columns": spec["columns"]}).name == "t"  # default name


def test_columns_given_as_a_mapping() -> None:
    parsed = parse({"columns": {"x": {"type": "numeric", "mean": 0, "sd": 1},
                                "f": {"type": "boolean", "p": 0.5}}})
    assert [c.name for c in parsed.columns] == ["x", "f"]


def test_a_broad_spec_builds_with_the_engine() -> None:
    spec = {
        "name": "broad",
        "columns": [
            {"name": "id", "type": "identifier", "start_value": 100},
            {"name": "token", "type": "identifier", "kind": "uuid4"},
            {"name": "n", "type": "numeric", "dist": "normal", "mean": 50, "sd": 5, "missing": 0.1},
            {"name": "ln", "type": "numeric", "dist": "lognormal", "mu": 2, "sigma": 0.5,
             "decimals": 2},
            {"name": "g", "type": "numeric", "dist": "gamma", "shape": 2, "scale": 3},
            {"name": "be", "type": "numeric", "dist": "beta", "a": 2, "b": 3, "lo": 0, "hi": 10},
            {"name": "u", "type": "numeric", "dist": "uniform", "lo": 0.5, "hi": 5.5,
             "decimals": 0, "dtype": "Int64"},
            {"name": "po", "type": "numeric", "dist": "poisson", "mean": 2},
            {"name": "nb", "type": "numeric", "dist": "negbinom", "mean": 2, "r": 3, "shift": 1},
            {"name": "c", "type": "categorical", "probs": {"a": 0.5, "b": 0.3, "c": 0.2}},
            {"name": "f", "type": "boolean", "p": 0.25},
            {"name": "d", "type": "datetime", "start": "2024-01-01", "end": "2024-06-30"},
            {"name": "ts", "type": "datetime", "start": "2024-01-01T00:00:00",
             "end": "2024-01-31T00:00:00"},
        ],
        "derived": {"total": "round(n * g, 2)", "big": "n > 50", "tier": "step(g, 'low', 5, 'high')",
                    "m": "month(d)", "typed": {"expression": "n * 2", "dtype": "Float64"}},
        "constraints": ["g >= 0.1"],
        "correlations": [{"columns": ["n", "g"], "rho": 0.4},
                         {"columns": ["f", "ln"], "rho": 0.5, "method": "latent"}],
        "missing": {"c": 0.05},
    }
    parsed = parse(spec)
    df = rows(parsed, 2000)
    assert df.height == 2000
    assert df["id"].min() == 100
    assert df.schema["big"] == pl.Boolean
    assert df.schema["tier"] == pl.String
    assert df.schema["m"] == pl.Int64
    assert df.schema["d"] == pl.Date
    assert set(df["tier"].drop_nulls().unique()) <= {"low", "high"}
    checks, _, _ = spec_checks(parsed, df)
    assert spec_status(checks) in ("matches", "rules_shifted"), [c for c in checks if not c.ok]


# ---------------------------------------------------------------------------------------------
# parse_spec: each common mistake gives one message naming the column and the fix
# ---------------------------------------------------------------------------------------------

NUM = {"type": "numeric"}


@pytest.mark.parametrize(("spec", "phrases"), [
    (one(name="income", type="numeric", dist="lognormal", mean=30, sd=10),
     ["column 'income'", "lognormal has no parameter 'mean'", "mu", "ln("]),
    (one(name="income", type="numeric", dist="lognormal", median=30),
     ["column 'income'", "unknown key 'median'"]),
    (one(name="wait", type="numeric", dist="gamma", mean=30, sd=10),
     ["column 'wait'", "gamma has no parameter 'mean'", "shape = (mean/sd)^2", "scale"]),
    (one(name="wait", type="numeric", dist="exponential", mean=3),
     ["column 'wait'", "unknown dist \"exponential\"", "gamma", "shape 1"]),
    (one(name="wait", type="numeric", dist="lognormal", mu=1),
     ["column 'wait'", "lognormal needs sigma"]),
    (one(name="n", type="integer"), ["column 'n'", "unknown type \"integer\"", "numeric", "Int64"]),
    (one(name="day", type="date"), ["column 'day'", "unknown type \"date\"", "datetime"]),
    (one(name="note", type="string"), ["column 'note'", "free text is not supported",
                                       "categorical", "uuid4"]),
    (one(name="mail", type="email"), ["column 'mail'", "e-mail", "identifier"]),
    (one(name="x"), ["column 'x'", "'type' is required"]),
    (one(name="plan", type="categorical", values=["a", "b"]),
     ["column 'plan'", "unknown key 'values'", "probs: {label: share}"]),
    (one(name="plan", type="categorical", labels=["a", "b"]),
     ["column 'plan'", "unknown key 'labels'", "probs"]),
    (one(name="plan", type="categorical", probs={"a": 70, "b": 30}),
     ["column 'plan'", "probs sum to 100", "divide each by 100"]),
    (one(name="plan", type="categorical", probs={"a": 0.5, "b": 0.3}),
     ["column 'plan'", "probs sum to 0.8", "sum to 1"]),
    (one(name="plan", type="categorical"), ["column 'plan'", "categorical needs probs"]),
    (one(name="vip", type="boolean", probability=0.1),
     ["column 'vip'", "unknown key 'probability'", "boolean takes p"]),
    (one(name="vip", type="boolean"), ["column 'vip'", "boolean needs p"]),
    (one(name="vip", type="boolean", p=3), ["column 'vip'", "p is a share", "3% is 0.03"]),
    (one(name="vip", type="boolean", p=0.1, mean=3),
     ["column 'vip'", "'mean' applies to numeric columns, not boolean"]),
    (one(name="day", type="datetime", min="2024-01-01", max="2024-02-01"),
     ["column 'day'", "unknown key 'min'", "datetime takes start and end"]),
    (one(name="day", type="datetime", start="2024-01-01"),
     ["column 'day'", "datetime needs start and end", "'end' is missing"]),
    (one(name="age", type="numeric", mean=40, sd=5, missing=5),
     ["column 'age'", "missing is a share in [0, 1)", "5% is 0.05"]),
    (one(name="age", type="numeric", mean=40, sd=5, missing=1),
     ["column 'age'", "missing is a share in [0, 1)"]),
    (one(name="key", type="identifier", kind="string_token"),
     ["column 'key'", "int_sequence or uuid4", "string_token is not available"]),
    (one(name="key", type="identifier", missing=0.1), ["column 'key'", "unknown key 'missing'"]),
    (one(name="key", type="identifier", start_value=1.5),
     ["column 'key'", "start_value must be a whole number"]),
    (one(name="x", type="numeric", mean=0, sd=1, decimals=-1),
     ["column 'x'", "decimals must be a whole number from 0 to 10"]),
    (one(name="x", type="numeric", mean=0, sd=1, dtype="int"),
     ["column 'x'", "dtype must be one of Int64, Float64"]),
    (one(name="x", type="numeric", mean="ten", sd=1),
     ["column 'x'", "parameter 'mean' must be a number"]),
    (one(name="x", type="numeric", mean=0, sd=1, params={"mu": 1}),
     ["column 'x'", "given twice"]),
    ({"columns": [{"name": "x", **NUM, "mean": 0, "sd": 1}], "rows": 100},
     ["spec", "unknown key 'rows'", "rows argument"]),
    ({"columns": [{"name": "x", **NUM, "mean": 0, "sd": 1}], "seed": 3},
     ["spec", "unknown key 'seed'", "seed argument"]),
    ({"columns": [{"name": "x", **NUM, "mean": 0, "sd": 1}], "rules": ["x > 0"]},
     ["spec", "unknown key 'rules'", "'constraints'"]),
    ({"columns": [{"name": "x", **NUM, "mean": 0, "sd": 1}], "colums": []},
     ["spec", "unknown key 'colums'", "did you mean 'columns'"]),
])
def test_common_mistakes(spec: dict[str, Any], phrases: list[str]) -> None:
    text = error(spec)
    for phrase in phrases:  # hints start with a capital letter
        assert phrase.lower() in text.lower(), (phrase, text)


def _two(**extra: Any) -> dict[str, Any]:
    return {"columns": [{"name": "age", **NUM, "mean": 40, "sd": 10},
                        {"name": "income", **NUM, "mean": 50, "sd": 10},
                        {"name": "id", "type": "identifier"}],
            **extra}


@pytest.mark.parametrize(("spec", "phrases"), [
    (_two(correlations=[{"columns": ["agee", "income"], "rho": 0.3}]),
     ["correlations[0]", "unknown column 'agee'", "did you mean 'age'"]),
    (_two(derived={"twice": "age * 2"}, correlations=[{"columns": ["twice", "income"], "rho": 0.3}]),
     ["correlations[0]", "'twice' is a derived column", "columns it is computed from"]),
    (_two(correlations=[{"columns": ["id", "income"], "rho": 0.3}]),
     ["correlations[0]", "'id' is an identifier"]),
    (_two(correlations=[{"columns": ["age", "age"], "rho": 0.3}]),
     ["correlations[0]", "correlated with itself"]),
    (_two(correlations=[{"columns": ["age", "income"], "rho": 1.5}]),
     ["correlations[0]", "strictly between -1 and 1", "1.5"]),
    (_two(correlations=[{"columns": ["age", "income"], "rho": -1}]),
     ["correlations[0]", "strictly between -1 and 1"]),
    (_two(correlations=[{"columns": ["age", "income"], "r": 0.3}]),
     ["correlations[0]", "unknown key 'r'", "use rho"]),
    (_two(correlations=[{"columns": ["age", "income"], "rho": 0.3, "method": "pearson"}]),
     ["correlations[0]", "spearman or latent"]),
    (_two(correlations=[{"columns": ["age"], "rho": 0.3}]),
     ["correlations[0]", "two column names"]),
    ({"columns": [{"name": "a", **NUM, "mean": 0, "sd": 1}, {"name": "a", "type": "boolean", "p": 0.5}]},
     ["column 'a'", "used twice", "unique"]),
    (one(name="__hidden", type="boolean", p=0.5), ["column '__hidden'", "reserved"]),
    ({"columns": ["age"]}, ["columns[0]", "must be an object"]),
    ({"columns": [{"type": "boolean", "p": 0.5}]}, ["columns[0]", "non-empty string 'name'"]),
    ({"columns": []}, ["spec", "non-empty list"]),
    (["not", "an", "object"], ["spec", "must be an object"]),
    (_two(derived={"age": "income * 2"}), ["derived column 'age'", "already a column"]),
    (_two(derived={"a2": "age * 2", "a2b": "a2 + 1"}, missing={"nope": 0.1}),
     ["missing", "unknown column 'nope'"]),
    (_two(missing={"id": 0.1}), ["missing", "identifier 'id' cannot have empty cells"]),
    (_two(missing={"age": 10}), ["missing['age']", "10% is 0.1"]),
    (_two(derived={"x": {"expression": "age * 2", "dtype": "Integer"}}),
     ["derived column 'x'", "dtype must be one of Float64, Int64, String, Boolean"]),
    (_two(derived={"x": {"expression": "age * 2", "dtype": "Int64", "unit": "years"}}),
     ["derived column 'x'", "{\"expression\": \"...\", \"dtype\": \"Int64\"}"]),
    (_two(derived={"x": {"dtype": "Int64"}}), ["derived column 'x'", "expression"]),
    (_two(derived={"x": ""}), ["derived column 'x'", "non-empty string"]),
    (_two(derived=["age * 2"]), ["derived[0]", "'column' and 'expression'"]),
    (_two(derived="age * 2"), ["derived", "{column: expression}"]),
    (_two(constraints="age > 1"), ["constraints", "list of expression strings"]),
    (_two(constraints=["age > 1", ""]), ["constraints[1]", "non-empty expression"]),
    (_two(build={"policy": "research"}), ["build", "standard or strict"]),
    (_two(build={"rows": 10}), ["build", "build accepts only"]),
    (one(name="day", type="datetime", start="2024-02-30", end="2024-03-31"),
     ["column 'day'", "start '2024-02-30' is not an ISO date", "YYYY-MM-DD"]),
    (one(name="day", type="datetime", start="01/02/2024", end="2024-03-31"),
     ["column 'day'", "not an ISO date"]),
    (one(name="day", type="datetime", start=20240101, end="2024-03-31"),
     ["column 'day'", "must be an ISO date or timestamp string"]),
    (one(name="day", type="datetime", start="2024-03-01", end="2024-02-01"),
     ["column 'day'", "end must be after start"]),
    (one(name="day", type="datetime", start="2024-03-01", end="2024-03-01"),
     ["column 'day'", "end must be after start"]),
    (one(name="day", type="datetime", start="2024-03-01T10:00:00", end="2024-03-01T09:00:00"),
     ["column 'day'", "end must be after start"]),
    (one(name="day", type="datetime", start="2024-01-01", end="2024-03-01T00:00:00"),
     ["column 'day'", "both be dates", "both timestamps"]),
    # a time zone on one end only (this used to raise a TypeError: an internal error)
    (one(name="day", type="datetime", start="2024-01-01T00:00:00Z", end="2024-03-01T00:00:00"),
     ["column 'day'", "time zone"]),
])
def test_more_mistakes(spec: Any, phrases: list[str]) -> None:
    text = error(spec)
    for phrase in phrases:  # hints start with a capital letter
        assert phrase.lower() in text.lower(), (phrase, text)


def test_too_many_columns_and_too_large() -> None:
    small = Limits(max_spec_columns=3)
    four = {"columns": [{"name": f"c{i}", "type": "boolean", "p": 0.5} for i in range(4)]}
    assert "4 columns is more than this server accepts (3)" in error(four, small)
    three = {"columns": four["columns"][:3], "derived": {"d": "c0 and c1"}}
    assert "4 columns in all is more than this server accepts (3)" in error(three, small)
    tiny = Limits(max_spec_bytes=200)
    big = {"columns": [{"name": f"column_{i}", "type": "boolean", "p": 0.5} for i in range(10)]}
    text = error(big, tiny)
    assert "this server accepts specs up to 200" in text
    parse(big)  # fine under the default limit


def test_a_json_string_spec_is_accepted() -> None:
    assert parse('{"columns": [{"name": "f", "type": "boolean", "p": 0.5}]}').columns[0].p == 0.5
    assert "must be a JSON object" in error("{not json")


# ---------------------------------------------------------------------------------------------
# derived types
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("expression", "dtype"), [
    ("x > 1", "Boolean"),
    ("x == y", "Boolean"),
    ("a != 'b'", "Boolean"),
    ("x >= 1 and y <= 2", "Boolean"),
    ("flag or other", "Boolean"),
    ("a implies b", "Boolean"),
    ("plan in ['a', 'b']", "Boolean"),
    ("not churned", "Boolean"),
    ("not (x > 1)", "Boolean"),
    ("(x > 1)", "Boolean"),
    ("((x > 1))", "Boolean"),
    ("abs(x - y) > 1", "Boolean"),
    ("is_null(churn_date)", "Boolean"),
    ("is_not_null(churn_date)", "Boolean"),
    ("lookup(plan, 'free', 'F', 'pro', 'P')", "String"),
    ("lookup(plan, 'free', 'F', 'pro', 'P', 'other')", "String"),
    ("lookup(plan, 'free', 'F', 'pro', 'P', null)", "String"),
    ("lookup(code, 1, 'one', 2, 'two')", "String"),
    ("lookup(plan, 'free', 0, 'pro', 29, 'enterprise', 299)", "Int64"),
    ("lookup(plan, 'free', 0, 'pro', 29, 5)", "Int64"),
    ("lookup(plan, 'free', 0.5, 'pro', 29)", "Float64"),
    ("lookup(plan, 'free', 0, 'pro', 29.5, 1)", "Float64"),
    ("lookup(plan, 'free', 0, 'pro', 2, 1.5)", "Float64"),
    ("lookup(plan, 'free', -1, 'pro', 2)", "Float64"),
    ("lookup(plan, 'free', true, 'pro', false)", "Boolean"),
    ("lookup(plan, 'free', true, 'pro', false, false)", "Boolean"),
    ("lookup(plan, 'free', 'F', 'pro', 2)", "Float64"),  # mixed: left as a number
    ("lookup(plan, 'a,b', 'x(1)', 'c)d', 'y, z')", "String"),  # commas and parens in strings
    ("step(amount, 'small', 1000, 'medium', 50000, 'large')", "String"),
    ("step(amount, 0, 1000, 1, 50000, 2)", "Int64"),
    ("step(amount, 0.5, 1000, 1.5)", "Float64"),
    ("floor(x)", "Int64"),
    ("ceil(x / 7)", "Int64"),
    ("round(x)", "Int64"),
    ("round(x, 0)", "Int64"),
    ("round(x, 2)", "Float64"),
    ("round(quantity * unit_price, 2)", "Float64"),
    ("year(d)", "Int64"),
    ("quarter(d)", "Int64"),
    ("month(d)", "Int64"),
    ("week(d)", "Int64"),
    ("day(d)", "Int64"),
    ("weekday(d)", "Int64"),
    ("fiscal_year(d, 7)", "Int64"),
    ("x * 2", "Float64"),
    ("x + y - 1", "Float64"),
    ("date_diff_days(b, a)", "Float64"),
    ("abs(x)", "Float64"),
    ("round(abs(x - y), 2)", "Float64"),
    ("floor(abs(x) + ceil(y))", "Int64"),
    ("round(lookup(plan, 'a', 1, 'b', 2) * x)", "Int64"),
    ("lookup(plan, 'a', 1, 'b', 2) * 1.5", "Float64"),
    # a call that is only part of the expression decides nothing (this was Int64: the engine
    # then rounded 1/4 to 0)
    ("round(x) / round(y)", "Float64"),
    ("floor(a) / ceil(b)", "Float64"),
    ("year(d) * 0.5", "Float64"),
    ("(x) + (y)", "Float64"),
    ("is_null(a) + is_null(b)", "Float64"),
    ("`weird name` > 3", "Boolean"),
    ("`a > b` * 2", "Float64"),  # an operator inside a backquoted name is a name
    ("'x > 1'", "Float64"),  # ... and inside a string it is text
    ("x * (y > 2)", "Float64"),
])
def test_infer_derived_type(expression: str, dtype: str) -> None:
    assert infer_derived_type(expression)[0] == dtype


def test_inferred_derived_types_hold_in_generated_rows() -> None:
    parsed = parse({
        "columns": [{"name": "x", **NUM, "dist": "poisson", "mean": 3},
                    {"name": "y", **NUM, "dist": "poisson", "mean": 3},
                    {"name": "plan", "type": "categorical", "probs": {"a": 0.5, "b": 0.5}}],
        "derived": {"ratio": "round(x) / round(y + 1)", "label": "lookup(plan, 'a', 'A', 'b', 'B')",
                    "big": "(x > 2)"},
    })
    df = rows(parsed, 500)
    assert df.schema["ratio"] == pl.Float64
    expect = df["x"].cast(pl.Float64) / (df["y"].cast(pl.Float64) + 1)
    assert (df["ratio"] - expect).abs().max() < 1e-9  # not rounded to whole numbers
    assert set(df["label"].unique()) == {"A", "B"}
    assert df.schema["big"] == pl.Boolean


def test_explicit_derived_dtype_and_logical_type() -> None:
    parsed = parse(_two(derived={"n": {"expression": "age * 2", "dtype": "Int64"},
                                 "s": {"expression": "age > 3", "dtype": "String"}}))
    d = {x.column: x for x in parsed.derived}
    assert (d["n"].dtype, d["n"].logical_type) == ("Int64", "discrete")
    assert (d["s"].dtype, d["s"].logical_type) == ("String", "categorical")
    assert parsed.engine_spec["derived"][0] == {"column": "n", "expression": "age * 2",
                                                "dtype": "Int64", "logical_type": "discrete"}


# ---------------------------------------------------------------------------------------------
# notes
# ---------------------------------------------------------------------------------------------


def test_integer_uniform_note() -> None:
    parsed = parse(one(name="stars", type="numeric", dist="uniform", lo=1, hi=5, decimals=0,
                       dtype="Int64"))
    assert len(parsed.notes) == 1
    note = parsed.notes[0]
    assert "'stars'" in note and "half the weight" in note
    assert "lo 0.5" in note and "hi 5.5" in note
    for quiet in (dict(lo=0.5, hi=5.5, decimals=0), dict(lo=1, hi=5), dict(lo=1, hi=5, decimals=2)):
        assert parse(one(name="s", type="numeric", dist="uniform", **quiet)).notes == ()


# ---------------------------------------------------------------------------------------------
# spec_checks on generated rows
# ---------------------------------------------------------------------------------------------

PLAIN = {
    "columns": [
        {"name": "id", "type": "identifier"},
        {"name": "age", **NUM, "dist": "normal", "mean": 40, "sd": 10, "missing": 0.1},
        {"name": "income", **NUM, "dist": "lognormal", "mu": 10, "sigma": 0.5},
        {"name": "wait", **NUM, "dist": "gamma", "shape": 2, "scale": 3},
        {"name": "score", **NUM, "dist": "beta", "a": 2, "b": 5, "lo": 0, "hi": 100},
        {"name": "u", **NUM, "dist": "uniform", "lo": 0, "hi": 10},
        {"name": "visits", **NUM, "dist": "poisson", "mean": 4},
        {"name": "items", **NUM, "dist": "negbinom", "mean": 3, "r": 2, "shift": 1},
        {"name": "plan", "type": "categorical", "probs": {"free": 0.6, "pro": 0.3, "team": 0.1}},
        {"name": "active", "type": "boolean", "p": 0.7},
        {"name": "joined", "type": "datetime", "start": "2024-01-01", "end": "2024-12-31"},
    ],
}


@pytest.fixture(scope="module")
def plain() -> tuple[ParsedSpec, pl.DataFrame]:
    parsed = parse(PLAIN)
    return parsed, rows(parsed, 5000, seed=1)


def test_plain_spec_all_checks_ok(plain: tuple[ParsedSpec, pl.DataFrame]) -> None:
    parsed, df = plain
    checks, omitted, notes = spec_checks(parsed, df)
    assert omitted == 0 and notes == []
    bad = [c for c in checks if not c.ok]
    assert bad == []
    assert spec_status(checks) == "matches"
    items = by_item(checks)
    assert {"id", "age", "age (empty cells)", "plan", "active", "joined"} <= set(items)
    assert not any(c.by_rules for c in checks)
    assert "lognormal median" in items["income"].asked
    assert items["id"].got == "5000 unique of 5000"


def test_a_wrong_frame_is_flagged(plain: tuple[ParsedSpec, pl.DataFrame]) -> None:
    parsed, df = plain
    n = df.height
    wrong = df.with_columns(
        (pl.col("age") + 15).alias("age"),                    # mean shifted by 1.5 sd
        (pl.col("wait") * 2).alias("wait"),                   # mean and sd doubled
        pl.when(pl.int_range(n) < n // 2).then(pl.lit("free")).otherwise(pl.col("plan"))
        .alias("plan"),                                       # free share well above 0.6
        pl.lit(True).alias("active"),                         # share true 1.0
        (pl.col("joined") + pl.duration(days=400)).alias("joined"),
        pl.lit(7).alias("id"),                                 # not unique
    )
    checks, _, _ = spec_checks(parsed, wrong)
    items = by_item(checks)
    for name in ("age", "wait", "plan", "active", "joined", "id"):
        assert not items[name].ok, items[name]
    assert items["income"].ok and items["visits"].ok
    assert spec_status(checks) == "differs"
    # failed checks come first
    flags = [c.ok for c in checks]
    assert flags == sorted(flags)
    # a dropped column is reported, and the check limit is honoured
    checks, omitted, _ = spec_checks(parsed, df.drop("u"), limit=3)
    assert len(checks) == 3 and omitted > 0
    assert checks[0].item == "u" and checks[0].got == "missing"


def test_extra_label_and_more_empty_cells_are_flagged(plain: tuple[ParsedSpec, pl.DataFrame]) -> None:
    parsed, df = plain
    n = df.height
    odd = df.with_columns(
        pl.when(pl.int_range(n) < 200).then(pl.lit("enterprise")).otherwise(pl.col("plan"))
        .alias("plan"),
        pl.when(pl.int_range(n) < n // 2).then(None).otherwise(pl.col("age")).alias("age"),
    )
    items = by_item(spec_checks(parsed, odd)[0])
    assert not items["plan"].ok
    assert not items["age (empty cells)"].ok


def test_by_rules_marking_direct_and_through_derived() -> None:
    direct = parse({"columns": [{"name": "x", **NUM, "mean": 0, "sd": 1},
                                {"name": "y", **NUM, "mean": 0, "sd": 1}],
                    "constraints": ["x >= 0"]})
    assert rule_columns(direct) == {"x"}
    items = by_item(spec_checks(direct, rows(direct, 3000))[0])
    assert items["x"].by_rules and not items["x"].ok
    assert not items["y"].by_rules and items["y"].ok
    checks = spec_checks(direct, rows(direct, 3000))[0]
    assert spec_status(checks) == "rules_shifted"

    through = parse({"columns": [{"name": "x", **NUM, "mean": 0, "sd": 1},
                                 {"name": "y", **NUM, "mean": 0, "sd": 1},
                                 {"name": "z", **NUM, "mean": 0, "sd": 1}],
                     "derived": {"twice": "x * 2", "again": "twice + `y`"},
                     "constraints": ["again >= -1"]})
    assert rule_columns(through) == {"x", "y"}
    checks, _, notes = spec_checks(through, rows(through, 3000))
    items = by_item(checks)
    assert items["x"].by_rules and items["y"].by_rules and not items["z"].by_rules
    if any(not c.ok for c in checks):
        assert any("by_rules" in n for n in notes)


def _suggested(text: str, key: str) -> float:
    match = re.search(rf"try {key} ([0-9.]+)", text)
    assert match, text
    return float(match.group(1))


def test_boolean_share_suggestion_lands_near_the_stated_share() -> None:
    def spec(p: float) -> dict[str, Any]:
        return {"columns": [{"name": "flag", "type": "boolean", "p": p},
                            {"name": "x", **NUM, "dist": "poisson", "mean": 1}],
                "constraints": ["not flag or x == 0"]}

    first = parse(spec(0.3))
    check = by_item(spec_checks(first, rows(first, 8000))[0])["flag"]
    assert check.by_rules and not check.ok
    assert "to land at 0.3 after the rules" in check.got
    better = _suggested(check.got, "p")
    assert better > 0.3
    second = parse(spec(better))
    df = rows(second, 8000, seed=5)
    got = float(df["flag"].cast(pl.Float64).mean())  # type: ignore[arg-type]
    assert abs(got - 0.3) < 0.03, (better, got)


def test_missing_share_suggestion_lands_near_the_stated_share() -> None:
    def spec(missing: float) -> dict[str, Any]:
        return {"columns": [{"name": "m", **NUM, "mean": 0, "sd": 1, "missing": missing}],
                "constraints": ["m >= 0"]}

    first = parse(spec(0.3))
    check = by_item(spec_checks(first, rows(first, 8000))[0])["m (empty cells)"]
    assert check.by_rules and not check.ok
    better = _suggested(check.got, "missing")
    assert better < 0.3
    df = rows(parse(spec(better)), 8000, seed=5)
    got = df["m"].null_count() / df.height
    assert abs(got - 0.3) < 0.03, (better, got)


def test_categorical_share_suggestion_lands_near_the_stated_shares() -> None:
    stated = {"a": 0.5, "b": 0.3, "c": 0.2}

    def spec(probs: dict[str, float]) -> dict[str, Any]:
        return {"columns": [{"name": "c", "type": "categorical", "probs": probs},
                            {"name": "x", **NUM, "mean": 0, "sd": 1}],
                "constraints": ["c != 'a' or x > 0"]}

    first = parse(spec(stated))
    check = by_item(spec_checks(first, rows(first, 8000))[0])["c"]
    assert check.by_rules and not check.ok
    match = re.search(r"try (a [0-9.]+, b [0-9.]+, c [0-9.]+)\)", check.got)
    assert match, check.got
    better = {k: float(v) for k, v in (p.split() for p in match.group(1).split(", "))}
    total = sum(better.values())
    better = {k: v / total for k, v in better.items()}
    df = rows(parse(spec(better)), 8000, seed=5)
    shares = df["c"].value_counts(normalize=True)
    got = dict(zip(shares["c"].to_list(), shares["proportion"].to_list()))
    for k, want in stated.items():
        assert abs(got[k] - want) < 0.03, (better, got)


def test_group_effect_texts() -> None:
    parsed = parse({
        "columns": [
            {"name": "fraud", "type": "boolean", "p": 0.2},
            {"name": "amount", **NUM, "dist": "lognormal", "mu": 4, "sigma": 0.5},
            {"name": "online", "type": "boolean", "p": 0.4},
            {"name": "tier", "type": "categorical", "probs": {"low": 0.4, "mid": 0.4, "high": 0.2}},
            {"name": "spend", **NUM, "mean": 100, "sd": 20},
            {"name": "kind", "type": "categorical", "probs": {"x": 0.5, "y": 0.5}},
        ],
        "correlations": [
            {"columns": ["fraud", "amount"], "rho": 0.6, "method": "latent"},
            {"columns": ["fraud", "online"], "rho": 0.5, "method": "latent"},
            {"columns": ["tier", "spend"], "rho": -0.5},
            {"columns": ["fraud", "kind"], "rho": 0.4, "method": "latent"},
            {"columns": ["tier", "kind"], "rho": 0.3},
        ],
    })
    items = by_item(spec_checks(parsed, rows(parsed, 5000))[0])
    bn = items["fraud ~ amount"]
    assert bn.ok and bn.got.startswith("median amount by fraud: true ")
    assert "false" in bn.got and "(n=" in bn.got
    assert "amount higher when fraud is true" in bn.asked
    bb = items["fraud ~ online"]
    assert bb.ok and bb.got.startswith("share of online true by fraud: true ")
    cn = items["tier ~ spend"]
    assert cn.ok and cn.got.startswith("median spend by tier: low ")
    assert "spend lower for later labels of tier" in cn.asked
    # a flag against a category is shown per label; two categories fall back to ranks
    # (both of these used to raise: a label has no median)
    bc = items["fraud ~ kind"]
    assert bc.ok and bc.got.startswith("share of fraud true by kind: x "), bc
    cc = items["tier ~ kind"]
    assert cc.ok and cc.got.startswith("rank correlation "), cc


def test_a_correlation_in_the_wrong_direction_is_flagged() -> None:
    parsed = parse({"columns": [{"name": "f", "type": "boolean", "p": 0.3},
                                {"name": "x", **NUM, "mean": 0, "sd": 1},
                                {"name": "y", **NUM, "mean": 0, "sd": 1}],
                    "correlations": [{"columns": ["f", "x"], "rho": 0.5, "method": "latent"},
                                     {"columns": ["x", "y"], "rho": 0.6}]})
    df = rows(parsed, 3000)
    assert all(c.ok for c in spec_checks(parsed, df)[0])
    flipped = df.with_columns((-pl.col("x")).alias("x"))
    items = by_item(spec_checks(parsed, flipped)[0])
    assert not items["f ~ x"].ok and not items["x ~ y"].ok


def test_value_shares_for_small_whole_number_columns() -> None:
    parsed = parse({"columns": [
        {"name": "stars", **NUM, "dist": "uniform", "lo": 0.5, "hi": 3.5, "decimals": 0,
         "dtype": "Int64"},
        {"name": "x", **NUM, "mean": 0, "sd": 1},
        {"name": "many", **NUM, "dist": "uniform", "lo": 0.5, "hi": 50.5, "decimals": 0},
    ]})
    items = by_item(spec_checks(parsed, rows(parsed, 3000))[0])
    shares = re.search(r"shares 1 ([0-9.]+), 2 ([0-9.]+), 3 ([0-9.]+)$", items["stars"].got)
    assert shares, items["stars"].got
    assert all(abs(float(s) - 1 / 3) < 0.05 for s in shares.groups())
    assert "shares" not in items["x"].got
    assert "shares" not in items["many"].got


def test_derived_column_empty_in_every_row_is_flagged() -> None:
    parsed = parse({"columns": [{"name": "plan", "type": "categorical",
                                 "probs": {"a": 0.5, "b": 0.5}}],
                    "derived": {"price": "lookup(plan, 'zzz', 10)"}})
    checks, _, notes = spec_checks(parsed, rows(parsed, 300))
    items = by_item(checks)
    assert not items["price"].ok and items["price"].got == "empty in every row"
    assert any("'price' is empty in every row" in n for n in notes)
    assert spec_status(checks) == "differs"


def test_spec_status() -> None:
    ok = SpecCheck(item="a", asked="x", got="x", ok=True)
    off = SpecCheck(item="b", asked="x", got="y", ok=False)
    shifted = SpecCheck(item="c", asked="x", got="y", ok=False, by_rules=True)
    shifted_ok = SpecCheck(item="d", asked="x", got="x", ok=True, by_rules=True)
    assert spec_status([]) == "matches"
    assert spec_status([ok, shifted_ok]) == "matches"
    assert spec_status([ok, shifted]) == "rules_shifted"
    assert spec_status([ok, shifted, off]) == "differs"
    assert spec_status([off]) == "differs"
