"""Pin ectype-mcp to the installed engine: every function in ``engine.py`` is exercised, and
every manifest and report attribute ``summaries.py`` reads is asserted, so an engine change that
breaks the server fails here first.

Fabricated data only; tables stay at a few thousand rows.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import ectype
import numpy as np
import polars as pl
import pytest

from ectype_mcp import engine, summaries

os.environ.setdefault("POLARS_MAX_THREADS", "4")

N_REFERENCE = 1000


# ---------------------------------------------------------------------------------------------
# fabricated inputs
# ---------------------------------------------------------------------------------------------


def full_spec() -> dict[str, Any]:
    """A spec using every column type, every dist, both identifier kinds, derived columns
    (a numeric lookup and a String column via the list form), rules, correlations, missing."""
    return {
        "name": "contract",
        "columns": [
            {"name": "order_id", "type": "identifier", "kind": "int_sequence"},
            {"name": "token", "type": "identifier", "kind": "uuid4"},
            {"name": "age", "type": "numeric", "dist": "normal", "mean": 41, "sd": 12,
             "decimals": 0, "dtype": "Int64"},
            {"name": "income", "type": "numeric", "dist": "lognormal", "mu": 10.5,
             "sigma": 0.6, "decimals": 2, "missing": 0.05},
            {"name": "wait", "type": "numeric", "dist": "gamma", "shape": 2, "scale": 3},
            {"name": "share", "type": "numeric", "dist": "beta", "a": 2, "b": 5, "lo": 0,
             "hi": 100},
            {"name": "score", "type": "numeric", "dist": "uniform", "lo": 0, "hi": 10},
            {"name": "visits", "type": "numeric", "dist": "poisson", "mean": 3},
            {"name": "items", "type": "numeric", "dist": "negbinom", "mean": 2, "r": 1.5,
             "shift": 1},
            {"name": "segment", "type": "categorical",
             "probs": {"retail": 0.6, "business": 0.3, "premium": 0.1}},
            {"name": "vip", "type": "boolean", "p": 0.1},
            {"name": "joined", "type": "datetime", "start": "2020-01-01", "end": "2024-06-30"},
            {"name": "shipped", "type": "datetime", "start": "2020-01-01", "end": "2024-12-31"},
        ],
        "correlations": [{"columns": ["income", "age"], "rho": 0.4}, ["wait", "score", -0.2]],
        "constraints": ["age >= 18", "date_diff_days(shipped, joined) >= 1"],
        "derived": [
            {"column": "price",
             "expression": "lookup(segment, 'retail', 10, 'business', 20, 'premium', 50) * 1.5"},
            {"column": "band", "expression": "step(income, 'low', 30000, 'mid', 80000, 'high')",
             "dtype": "String", "logical_type": "categorical"},
        ],
        "missing": {"wait": 0.02},
        "build": {"n_reference": N_REFERENCE, "seed": 0},
    }


def orders_table(n: int = 2000, seed: int = 1, income_shift: float = 0.0) -> pl.DataFrame:
    """A table with structure the profiler models: an ordering of dates with a weekly
    pattern, a computed weekday name, a sum, an entity group and personal-looking columns."""
    rng = np.random.default_rng(seed)
    k = 40
    tiers = np.array(["bronze", "silver", "gold", "platinum"])[rng.integers(0, 4, k)]
    who = rng.integers(0, k, n)
    monday = np.datetime64("2022-01-03") + 7 * rng.integers(0, 150, n).astype("timedelta64[D]")
    opened = monday + rng.choice(5, n, p=[0.3, 0.2, 0.2, 0.2, 0.1]).astype("timedelta64[D]")
    closed = opened + rng.integers(0, 12, n).astype("timedelta64[D]")
    qty = rng.poisson(2, n) + 1
    price = np.round(rng.gamma(3.0, 8.0, n), 2) + 1.0
    female = rng.integers(0, 40, n)
    male = rng.integers(0, 40, n)
    return pl.DataFrame({
        "order_code": [f"ORD-{i:06d}" for i in range(n)],
        "customer_name": [f"Customer {i:03d} Example" for i in who],
        "email": [f"client{i:03d}@mail.test" for i in who],
        "tier": tiers[who],
        "channel": rng.choice(["web", "store", "phone"], n, p=[0.6, 0.3, 0.1]),
        "quantity": qty,
        "unit_price": price,
        "income": np.round(rng.lognormal(10.0, 0.5, n) + income_shift, 2),
        "opened": pl.Series(opened),
        "closed": pl.Series(closed),
        "female": female,
        "male": male,
        "residents": female + male,
        "comment": rng.choice(["fast please", "gift wrap", "call first"], n),
    }).with_columns(pl.col("opened").dt.strftime("%A").alias("weekday"))


# ---------------------------------------------------------------------------------------------
# fixtures (module scope: fitting is the slow part)
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def work(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("contract")


@pytest.fixture(scope="module")
def authored() -> engine.Fingerprint:
    return engine.author(full_spec())


@pytest.fixture(scope="module")
def table() -> pl.DataFrame:
    return orders_table()


@pytest.fixture(scope="module")
def fitted(table: pl.DataFrame) -> engine.Fingerprint:
    return engine.profile(table.head(1500), name="orders", constraints=["quantity >= 1"],
                          derived={"total": "round(quantity * unit_price, 2)"},
                          overrides={"tier": {"role": "pseudonym"},
                                     "comment": {"role": "excluded"}})


# ---------------------------------------------------------------------------------------------
# versions and the public surface
# ---------------------------------------------------------------------------------------------


def test_versions_and_aliases() -> None:
    assert engine.ENGINE_VERSION == ectype.__version__
    assert engine.FORMAT_VERSION == ectype.FORMAT_VERSION
    assert engine.is_supported_engine(), (engine.ENGINE_VERSION, engine.SUPPORTED_ENGINE)
    assert engine.engine_supported()
    assert engine.is_supported_engine("0.1.1") and engine.is_supported_engine("0.2.0")
    assert engine.is_supported_engine("0.3.0") and engine.is_supported_engine("0.4.0")
    assert not engine.is_supported_engine("0.5.0")
    assert not engine.is_supported_engine("0.0.9")
    assert not engine.is_supported_engine("garbage")
    assert engine.Fingerprint is ectype.Fingerprint
    assert engine.ValidationReport is ectype.ValidationReport
    assert engine.DriftReport is ectype.DriftReport
    assert engine.EngineFailure is ectype.EctypeError
    for name in ("ProfilingError", "ExpressionError", "ConstraintError", "GenerationError",
                 "FingerprintError", "IntegrityError", "VersionError", "PolicyError",
                 "ScenarioError"):
        assert issubclass(getattr(ectype, name), ectype.EctypeError), name


# ---------------------------------------------------------------------------------------------
# authoring
# ---------------------------------------------------------------------------------------------


def test_author_every_column_type(authored: engine.Fingerprint) -> None:
    m = authored.manifest
    by_name = {c.name: c for c in m.columns}
    assert by_name["order_id"].role.value == "identifier"
    assert m.model.identifiers["order_id"].kind == "int_sequence"
    assert m.model.identifiers["token"].kind == "uuid4"
    assert by_name["age"].physical_dtype == "Int64"
    assert by_name["visits"].logical_type.value == "discrete"
    assert by_name["segment"].logical_type.value == "categorical"
    assert by_name["vip"].physical_dtype == "Boolean"
    assert by_name["joined"].physical_dtype == "Date"
    assert by_name["band"].physical_dtype == "String"
    assert by_name["band"].role.value == "derived"
    assert by_name["income"].null_fraction == pytest.approx(0.05)
    assert [d.column for d in m.model.derived] == ["price", "band"]
    assert [c.id for c in m.constraints.confirmed] == ["user_1", "user_2"]
    assert engine.rule_count(authored) == 2
    assert engine.origin(authored) == "authored"
    spec = engine.authored_spec(authored)
    assert spec is not None and spec["name"] == "contract"
    assert [c["name"] for c in spec["columns"]][:2] == ["order_id", "token"]
    assert spec["derived"][1]["dtype"] == "String"
    assert engine.column_count(authored) == 15
    assert engine.output_columns(authored)[:3] == ["order_id", "token", "age"]
    cal, sealed = engine.targets_count(authored)
    assert cal > 0 and sealed > 0


def test_generate_in_memory_is_deterministic(authored: engine.Fingerprint) -> None:
    df, stats = engine.generate(authored, rows=400, seed=3)
    again, _ = engine.generate(authored, rows=400, seed=3)
    other, _ = engine.generate(authored, rows=400, seed=4)
    assert df.height == 400 and stats.rows == 400 and stats.seed == 3
    assert df.columns == engine.output_columns(authored)
    assert engine.output_dtypes(authored) == {k: str(v) for k, v in df.schema.items()}
    assert df.equals(again)
    assert not df.equals(other)
    assert (df["age"] >= 18).all()
    assert (df["shipped"] > df["joined"]).all()
    assert set(df["band"].drop_nulls().unique()) <= {"low", "mid", "high"}
    assert 0.0 < stats.acceptance_rate < 1.0  # the date rule redraws rows
    assert set(stats.rule_rejections) == {"user_1", "user_2"}
    assert stats.rule_rejections["user_2"] > 0
    assert isinstance(stats.notes, list) and stats.seconds >= 0.0


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_generate_to_and_read_back(authored: engine.Fingerprint, work: Path, fmt: str) -> None:
    a, b, c = (work / f"gen_{x}.{fmt}" for x in ("a", "b", "c"))
    stats = engine.generate_to(authored, a, rows=500, seed=7, fmt=fmt)  # type: ignore[arg-type]
    engine.generate_to(authored, b, rows=500, seed=7, fmt=fmt)  # type: ignore[arg-type]
    engine.generate_to(authored, c, rows=500, seed=8, fmt=fmt)  # type: ignore[arg-type]
    assert stats.rows == 500 and stats.seed == 7
    assert a.read_bytes() == b.read_bytes()
    assert a.read_bytes() != c.read_bytes()
    back = engine.read_table(a)
    assert back.height == 500
    assert back.columns == engine.output_columns(authored)
    in_memory, _ = engine.generate(authored, rows=500, seed=7)
    if fmt == "parquet":
        assert back.equals(in_memory)


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_write_table_round_trip(authored: engine.Fingerprint, work: Path, fmt: str) -> None:
    df, _ = engine.generate(authored, rows=300, seed=1)
    path = work / f"written.{fmt}"
    engine.write_table(df, path, fmt=fmt)  # type: ignore[arg-type]
    back = engine.read_table(path)
    assert back.shape == df.shape and back.columns == df.columns
    if fmt == "parquet":
        assert back.equals(df)
    else:
        assert back["order_id"].to_list() == df["order_id"].to_list()


def test_save_load_round_trip(authored: engine.Fingerprint, fitted: engine.Fingerprint,
                              work: Path) -> None:
    for fp, name in ((authored, "authored.dfp"), (fitted, "fitted.dfp")):
        path = work / name
        engine.save_fingerprint(fp, path)
        loaded = engine.load_fingerprint(path)
        assert loaded.content_hash() == fp.content_hash()
        assert engine.origin(loaded) == engine.origin(fp)
        assert engine.authored_spec(loaded) == engine.authored_spec(fp)


def test_validate_authored(authored: engine.Fingerprint) -> None:
    df, _ = engine.generate(authored, rows=1000, seed=1)
    report = engine.validate(authored, df)
    assert isinstance(report, ectype.ValidationReport)
    assert report.holdout is None
    s = summaries.summarize_validation(report)
    assert s.rows == 1000
    assert s.structure.endswith("checks ok")
    assert s.rules == "2/2 hard rules hold on every row"
    assert s.holdout is None
    broken = df.with_columns(pl.lit(5, dtype=pl.Int64).alias("age")).drop("vip")
    bad = summaries.summarize_validation(engine.validate(authored, broken))
    assert not bad.passed
    assert any(r.startswith("structural: column_names") for r in bad.failure_reasons)
    assert any("user_1" in r for r in bad.failure_reasons)
    assert "broken: user_1" in bad.rules


# ---------------------------------------------------------------------------------------------
# profiling
# ---------------------------------------------------------------------------------------------


def test_profile_roles_and_structure(fitted: engine.Fingerprint) -> None:
    m = fitted.manifest
    roles = {c.name: c.role.value for c in m.columns}
    assert roles["tier"] == "pseudonym"
    assert roles["comment"] == "excluded"
    assert roles["customer_name"] == "pseudonym"
    assert roles["order_code"] == "identifier"
    assert "comment" not in engine.output_columns(fitted)
    assert engine.origin(fitted) == "fitted"
    assert engine.authored_spec(fitted) is None
    assert [c.expression for c in m.constraints.confirmed] == ["quantity >= 1"]
    assert engine.rule_count(fitted) == 1
    assert any(d.column == "total" for d in m.model.derived)
    assert m.model.joint is not None and m.model.joint.kind == "gaussian_copula"
    # the structure the summaries render
    assert any(t.kind == "difference" and t.target == "closed" for t in m.model.transforms)
    assert any(s.total == "residents" for s in m.model.sums)
    assert any(c.column == "opened" for c in m.model.calendars)
    assert any(d.column == "weekday" for d in m.model.derived)
    df, stats = engine.generate(fitted, rows=500, seed=2)
    assert df.columns == engine.output_columns(fitted)
    assert engine.output_dtypes(fitted) == {k: str(v) for k, v in df.schema.items()}
    assert engine.column_count(fitted) == df.width
    assert stats.rows == 500


def test_profile_chain_copula(table: pl.DataFrame) -> None:
    small = table.select("channel", "quantity", "unit_price", "income").head(800)
    fp = engine.profile(small, name="chain", joint="chain_copula", policy="strict")
    assert fp.manifest.model.joint is not None
    assert fp.manifest.model.joint.kind == "chain_copula"
    assert fp.manifest.disclosure_policy.profile == "strict"
    df, _ = engine.generate(fp, rows=200, seed=1)
    assert df.height == 200


def test_validate_with_holdout(fitted: engine.Fingerprint, table: pl.DataFrame) -> None:
    synthetic, _ = engine.generate(fitted, rows=1000, seed=5)
    holdout = table.tail(500)
    report = engine.validate(fitted, synthetic, holdout=holdout, sensitivity="lenient")
    assert report.holdout is not None
    s = summaries.summarize_validation(report)
    assert s.holdout is not None and s.holdout.endswith("targets passed on real holdout rows")
    assert s.rules == "1/1 hard rules hold on every row"
    assert len(s.notes) <= 5 and len(s.worst_targets) <= 5


def test_read_table_csv_and_parquet(table: pl.DataFrame, work: Path) -> None:
    small = table.head(100)
    small.write_csv(work / "real.csv")
    small.write_parquet(work / "real.parquet")
    csv = engine.read_table(work / "real.csv")
    pq = engine.read_table(work / "real.parquet")
    assert csv.shape == pq.shape == small.shape
    assert pq.equals(small)
    assert csv["opened"].dtype == pl.Date  # CSV is read with date parsing


# ---------------------------------------------------------------------------------------------
# drift
# ---------------------------------------------------------------------------------------------


def test_compare(fitted: engine.Fingerprint, table: pl.DataFrame) -> None:
    same = summaries.summarize_drift(engine.compare(fitted, fitted))
    assert same.verdict == "no_drift" and same.targets_drifted == 0
    assert same.targets_compared > 0 and same.schema_changes == []
    shifted_table = orders_table(n=1500, seed=9, income_shift=60000.0).with_columns(
        pl.when(pl.int_range(pl.len()) % 4 == 0).then(pl.lit("kiosk"))
        .otherwise(pl.col("channel")).alias("channel"))
    shifted = engine.profile(shifted_table, name="orders", constraints=["quantity >= 1"],
                             derived={"total": "round(quantity * unit_price, 2)"},
                             overrides={"tier": {"role": "pseudonym"},
                                        "comment": {"role": "excluded"}},
                             policy="strict")
    report = engine.compare(fitted, shifted, sensitivity="standard")
    assert isinstance(report, ectype.DriftReport)
    assert report.drifted
    assert set(report.schema) >= {"added", "removed", "type_changes", "role_changes",
                                  "category_changes", "notes", "pseudonymised"}
    assert "tier" in report.schema["pseudonymised"]
    s = summaries.summarize_drift(report)
    assert s.verdict == "drift"
    assert any(c.startswith("income ") for c in s.top_columns)
    assert "category set of channel changed: 1 added, 0 removed" in s.schema_changes
    assert any("disclosure policies differ" in w for w in s.warnings)
    assert "kiosk" not in s.model_dump_json()


# ---------------------------------------------------------------------------------------------
# summaries over every result (pins the attributes summaries read)
# ---------------------------------------------------------------------------------------------


def test_manifest_attributes_summaries_read(authored: engine.Fingerprint,
                                            fitted: engine.Fingerprint) -> None:
    for fp in (authored, fitted):
        m = fp.manifest
        assert isinstance(m.dataset.name, str) and isinstance(m.dataset.source_records, int)
        for c in m.columns:
            assert isinstance(c.name, str) and isinstance(c.physical_dtype, str)
            assert isinstance(c.logical_type.value, str) and isinstance(c.role.value, str)
            assert 0.0 <= c.null_fraction <= 1.0
            assert c.n_unique is None or isinstance(c.n_unique, int)
        model = m.model
        for name in ("transforms", "orderings", "derived", "sums", "calendars", "entities"):
            assert isinstance(getattr(model, name), list), name
        assert isinstance(model.column_order, list) and isinstance(model.references, dict)
        for t in model.transforms:
            assert {"kind", "target", "inputs", "params"} <= set(type(t).model_fields)
        for o in model.orderings:
            assert isinstance(o.lower, list) and isinstance(o.upper, list)
        for s in model.sums:
            assert isinstance(s.parts, list) and isinstance(s.signs, list)
            assert s.total is not None or s.constant is not None
        for cal in model.calendars:
            assert isinstance(cal.column, str) and isinstance(cal.anchors, list)
        for e in model.entities:
            assert isinstance(e.key, str)
            assert all(isinstance(a.column, str) for a in e.attributes)
        for sc in fp.suggested_constraints:
            assert {"family", "confidence_label", "expression", "evidence"} <= \
                set(type(sc).model_fields)
        for cc in m.constraints.confirmed:
            assert isinstance(cc.id, str) and isinstance(cc.expression, str)
        dd = m.disclosure_diagnostics
        assert isinstance(dd.warnings, list) and isinstance(dd.pooled_categories, dict)
        assert isinstance(m.disclosure_policy.profile, str)
        assert isinstance(m.provenance.engine_version, str)
        assert isinstance(m.provenance.config, dict)
        assert m.fingerprint_version == ectype.FORMAT_VERSION
        assert isinstance(m.targets.n_calibration, int) and isinstance(m.targets.n_sealed, int)
        assert len(fp.content_hash()) == 64
    assert any(sc.expression for sc in fitted.suggested_constraints)


def test_inspect_both_origins(authored: engine.Fingerprint, fitted: engine.Fingerprint) -> None:
    a = summaries.inspect(authored)
    assert a.origin == "authored" and a.spec is not None and a.spec_note is None
    assert "user_2: date_diff_days(shipped, joined) >= 1" in a.rules
    assert any("lookup(segment, 'retail', 10" in r for r in a.table.relationships)
    assert a.table.identifier_columns == ["order_id", "token"]
    assert a.engine_version == ectype.__version__
    f = summaries.inspect(fitted)
    assert f.origin == "fitted" and f.spec is None and f.spec_note is None
    assert f.rules == ["user_1: quantity >= <value>"]
    assert f.table.personal_columns == ["customer_name", "email", "tier"] or \
        set(f.table.personal_columns) >= {"customer_name", "tier"}
    assert f.table.excluded_columns == ["comment"]
    # a declared derived column new to the source has no ColumnSchema in the manifest
    assert any(c.name == "total" and c.role == "derived" for c in f.table.columns)
    assert len(f.table.columns) == f.table.column_count + len(f.table.excluded_columns)
    rel = f.table.relationships
    assert "closed >= opened (closed = opened + gap)" in rel
    assert "residents = female + male" in rel
    assert "opened: weekly pattern of dates" in rel
    assert any(r.startswith("weekday = lookup(weekday(opened), <value>") for r in rel)
    assert f.targets == "{} calibration + {} sealed".format(*engine.targets_count(fitted))
    json.loads(f.model_dump_json())


# ---------------------------------------------------------------------------------------------
# error messages
# ---------------------------------------------------------------------------------------------


def _raises(fn: Any) -> BaseException:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return exc
    raise AssertionError("expected an exception")


def test_error_bad_spec() -> None:
    exc = _raises(lambda: engine.author({"columns": [{"name": "x", "dist": "weird"}]}))
    assert isinstance(exc, engine.EngineFailure)
    assert type(exc).__name__ == "AuthoringError"
    msg = engine.error_message(exc, real_data=False)
    assert msg is not None and msg.startswith("Spec error:")
    assert "unknown distribution 'weird'" in msg


def test_error_bad_expression_in_spec() -> None:
    spec = full_spec()
    spec["constraints"] = ["age >= >= 18"]
    msg = engine.error_message(_raises(lambda: engine.author(spec)), real_data=False)
    assert msg is not None and msg.startswith("Spec error:")
    assert "unexpected '>='" in msg and "age >= >= 18" in msg


def test_error_contradictory_correlations() -> None:
    spec = full_spec()
    spec["correlations"] = [["age", "wait", 0.95], ["age", "score", 0.95],
                            ["wait", "score", -0.95]]
    msg = engine.error_message(_raises(lambda: engine.author(spec)), real_data=False)
    assert msg is not None and "Conflicting pairs" in msg and "Weaken or remove" in msg


def test_error_infeasible_rule(table: pl.DataFrame) -> None:
    fp = engine.profile(table.select("quantity", "income").head(400), name="x",
                        constraints=["quantity > 1000"])
    exc = _raises(lambda: engine.generate(fp, rows=100, seed=1))
    assert isinstance(exc, ectype.GenerationError)
    msg = engine.error_message(exc, real_data=False)
    assert msg is not None and msg.startswith("Generation failed:")
    assert "user_1" in msg and "loosen or remove the rule" in msg
    spec = full_spec()
    spec["constraints"] = ["age > 500"]
    msg = engine.error_message(_raises(lambda: engine.author(spec)), real_data=False)
    assert msg is not None and msg.startswith("Spec error:") and "loosen or remove" in msg


def test_error_corrupt_fingerprint(authored: engine.Fingerprint, work: Path) -> None:
    path = work / "corrupt.dfp"
    engine.save_fingerprint(authored, path)
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    exc = _raises(lambda: engine.load_fingerprint(path))
    assert isinstance(exc, ectype.FingerprintError)
    msg = engine.error_message(exc, real_data=False)
    assert msg is not None and msg.startswith("Not a valid fingerprint:")
    assert "changed after it was written" in msg
    path.write_bytes(b"not a fingerprint")
    msg = engine.error_message(_raises(lambda: engine.load_fingerprint(path)), real_data=False)
    assert msg is not None and msg.startswith("Not a valid fingerprint:")
    missing = engine.error_message(
        _raises(lambda: engine.load_fingerprint(work / "nope.dfp")), real_data=False)
    assert missing is not None and "not found" in missing


def test_error_profiling_paths(table: pl.DataFrame) -> None:
    small = table.select("quantity", "unit_price", "channel").head(200)
    policy = _raises(lambda: engine.profile(small, name="x", policy="weird"))
    assert isinstance(policy, ectype.PolicyError)
    msg = engine.error_message(policy, real_data=True)
    assert msg is not None and msg.startswith("Policy error:") and "'weird'" in msg

    unknown = _raises(lambda: engine.profile(small, name="x", overrides={"q": {"role": "excluded"}}))
    assert isinstance(unknown, ectype.ProfilingError)
    msg = engine.error_message(unknown, real_data=True)
    assert msg == ("Profiling failed: override for unknown column 'q'; columns are "
                   "['quantity', 'unit_price', 'channel']")

    pseudo = _raises(lambda: engine.profile(small, name="x",
                                            overrides={"unit_price": {"role": "pseudonym"}}))
    msg = engine.error_message(pseudo, real_data=True)
    assert msg is not None and "cannot have the role 'pseudonym'" in msg

    expr = _raises(lambda: engine.profile(small, name="x", derived={"y": "quantity +* 2"}))
    assert isinstance(expr, ectype.ExpressionError)
    real = engine.error_message(expr, real_data=True)
    assert real is not None and real.startswith("Expression error: unexpected '*'")
    assert "quantity +* 2" not in real and "\n" not in real
    plain = engine.error_message(expr, real_data=False)
    assert plain is not None and "quantity +* 2" in plain

    col = _raises(lambda: engine.profile(small, name="x", constraints=["nope > 1"]))
    msg = engine.error_message(col, real_data=True)
    assert msg is not None and "unknown column 'nope'" in msg


def test_error_constraint_and_generic_classes(authored: engine.Fingerprint) -> None:
    exc = _raises(lambda: authored.confirm_constraint("no_such_id"))
    assert isinstance(exc, ectype.ConstraintError)
    msg = engine.error_message(exc, real_data=False)
    assert msg is not None and msg.startswith("Rule error:") and "no_such_id" in msg
    # messages that can carry data are withheld on real-data paths
    leaky = ectype.ProfilingError("entities: 'x' cannot be an attribute of 'y': ZQXSECRET")
    withheld = engine.error_message(leaky, real_data=True)
    assert withheld is not None and "ZQXSECRET" not in withheld
    assert withheld.startswith("Profiling failed (ProfilingError). Details are withheld")
    for cls in (ectype.GenerationError, ectype.ScenarioError, ectype.IntegrityError):
        m = engine.error_message(cls("value 'ZQXSECRET' here"), real_data=True)
        assert m is not None and "ZQXSECRET" not in m and "withheld" in m
    version = engine.error_message(ectype.VersionError("format 9.9 not supported"),
                                   real_data=False)
    assert version is not None and version.startswith("Unsupported fingerprint version:")
    scenario = engine.error_message(ectype.ScenarioError("bad"), real_data=False)
    assert scenario == "Scenario error: bad"
    assert engine.error_message(ValueError("x"), real_data=False) is None
    assert engine.error_message(KeyboardInterrupt(), real_data=True) is None
    long = engine.error_message(ectype.EctypeError("x" * 5000), real_data=False)
    assert long is not None and len(long) <= 1500

