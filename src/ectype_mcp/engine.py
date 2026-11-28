"""The engine adapter: the only module of ectype-mcp that imports ``ectype``.

Everything the server asks of the Ectype engine goes through the functions here, and they use
only the engine's public API: names in ``ectype.__all__`` plus the documented
``ectype.authoring.build_from_spec``. Attribute access on returned objects (``fp.manifest``,
``report.sections`` ...) is pinned by ``tests/test_engine_contract.py``, so an engine change that
breaks the server fails one file and one test, loudly.
"""

from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import ectype
import polars as pl
from ectype.authoring import build_from_spec

__all__ = [
    "ENGINE_VERSION",
    "FORMAT_VERSION",
    "SUPPORTED_ENGINE",
    "DriftReport",
    "EngineFailure",
    "Fingerprint",
    "GenerationStats",
    "ValidationReport",
    "author",
    "authored_spec",
    "column_count",
    "compare",
    "engine_supported",
    "error_message",
    "generate",
    "generate_to",
    "is_supported_engine",
    "load_fingerprint",
    "origin",
    "output_columns",
    "output_dtypes",
    "profile",
    "read_table",
    "rule_count",
    "save_fingerprint",
    "targets_count",
    "validate",
    "write_table",
]

ENGINE_VERSION: str = ectype.__version__
FORMAT_VERSION: str = ectype.FORMAT_VERSION
SUPPORTED_ENGINE: str = ">=0.1.0,<0.4"

Fingerprint = ectype.Fingerprint
ValidationReport = ectype.ValidationReport
DriftReport = ectype.DriftReport
EngineFailure = ectype.EctypeError

_MESSAGE_LIMIT = 1500


def is_supported_engine(version: str = ENGINE_VERSION) -> bool:
    """True when ``version`` lies in :data:`SUPPORTED_ENGINE` (``>=0.1.0,<0.4``)."""
    m = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if m is None:
        return False
    parts = tuple(int(x) for x in m.groups())
    return (0, 1, 0) <= parts < (0, 4, 0)


def engine_supported() -> bool:
    """True when the installed engine (:data:`ENGINE_VERSION`) is inside SUPPORTED_ENGINE."""
    return is_supported_engine(ENGINE_VERSION)


def rule_count(fp: Fingerprint) -> int:
    """Number of confirmed hard constraints."""
    return sum(1 for c in fp.manifest.constraints.confirmed if c.severity.value == "hard")


# ---------------------------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------------------------


def author(spec: Mapping[str, Any]) -> Fingerprint:
    """Build a fingerprint from an authoring spec (no data)."""
    return build_from_spec(spec)


def profile(
    df: pl.DataFrame,
    *,
    name: str,
    policy: str = "standard",
    joint: str = "gaussian_copula",
    constraints: Sequence[str] = (),
    derived: Mapping[str, str] | None = None,
    overrides: Mapping[str, Mapping[str, str]] | None = None,
) -> Fingerprint:
    """Fit a fingerprint to a real table."""
    profiler = ectype.Profiler(
        policy=policy,
        joint=joint,
        name=name,
        constraints=list(constraints) or None,
        derived=dict(derived) if derived else None,
        overrides={k: dict(v) for k, v in overrides.items()} if overrides else None,
    )
    return profiler.fit(df)


def read_table(path: Path) -> pl.DataFrame:
    """Read a table file (format from the extension). Parser errors are not engine errors."""
    return cast(pl.DataFrame, ectype.read_table(str(path)))


def load_fingerprint(path: Path) -> Fingerprint:
    """Load a ``.dfp`` with the engine's full integrity checks."""
    return ectype.load(str(path))


def save_fingerprint(fp: Fingerprint, path: Path) -> None:
    """Write a deterministic ``.dfp``."""
    fp.save(path)


def origin(fp: Fingerprint) -> Literal["authored", "fitted"]:
    """``authored`` for a fingerprint built from a spec (no real data), else ``fitted``."""
    config = fp.manifest.provenance.config
    return "authored" if isinstance(config, Mapping) and config.get("mode") == "schema_driven" \
        else "fitted"


def authored_spec(fp: Fingerprint) -> dict[str, Any] | None:
    """The normalised spec stored in an authored fingerprint, else ``None``."""
    if origin(fp) != "authored":
        return None
    spec = fp.manifest.provenance.config.get("spec")
    return dict(spec) if isinstance(spec, Mapping) else None


def output_columns(fp: Fingerprint) -> list[str]:
    """The columns a generated table has, in order (excluded columns are left out)."""
    m = fp.manifest
    kept = {c.name for c in m.columns if c.role.value != "excluded"}
    order = [c for c in m.model.column_order if c in kept]
    order += [c.name for c in m.columns if c.name in kept and c.name not in order]
    # a derived column that is new to the source has no ColumnSchema and is not in
    # column_order: the engine appends it to the output in declaration order
    order += [d.column for d in m.model.derived if d.column not in order]
    return order


def output_dtypes(fp: Fingerprint) -> dict[str, str]:
    """Output column -> manifest physical dtype string, in output order.

    A derived column that is new to the source has no ColumnSchema; its dtype is then read from
    a small generated sample (only in that case).
    """
    known = {c.name: str(c.physical_dtype) for c in fp.manifest.columns}
    names = output_columns(fp)
    missing = [n for n in names if n not in known]
    if missing:
        sample = ectype.Generator(fp).generate(20, seed=0)
        known.update({n: str(sample.schema[n]) for n in missing if n in sample.columns})
    return {n: known.get(n, "String") for n in names}


def column_count(fp: Fingerprint) -> int:
    """Number of output columns."""
    return len(output_columns(fp))


# ---------------------------------------------------------------------------------------------
# Generation, validation, drift
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationStats:
    """What a generation run achieved."""

    rows: int
    seed: int
    acceptance_rate: float  # share of drawn candidate rows that passed the rules (1.0 = none redrawn)
    rule_rejections: dict[str, int] = field(default_factory=dict)  # constraint id -> rows rejected
    notes: list[str] = field(default_factory=list)
    seconds: float = 0.0


def generate_to(
    fp: Fingerprint, path: Path, *, rows: int, seed: int, fmt: Literal["csv", "parquet"]
) -> GenerationStats:
    """Stream ``rows`` rows to ``path`` (CSV or Parquet). Same seed, same file."""
    started = time.perf_counter()
    manifest = ectype.Generator(fp).generate_to(path, rows, seed=seed, format=fmt)
    return _stats(manifest, time.perf_counter() - started)


def generate(fp: Fingerprint, *, rows: int, seed: int) -> tuple[pl.DataFrame, GenerationStats]:
    """Generate exactly ``rows`` rows in memory. Same seed, same frame."""
    started = time.perf_counter()
    gen = ectype.Generator(fp)
    df = gen.generate(rows, seed=seed)
    manifest = gen.last_manifest
    if manifest is None:  # pragma: no cover - the engine always sets it after generate
        raise RuntimeError("the engine did not record a generation manifest")
    return df, _stats(manifest, time.perf_counter() - started)


def write_table(df: pl.DataFrame, path: Path, *, fmt: Literal["csv", "parquet"]) -> None:
    """Write a frame as CSV or Parquet."""
    ectype.write_table(df, path, format=fmt)


def targets_count(fp: Fingerprint) -> tuple[int, int]:
    """(calibration, sealed) target counts recorded in the manifest."""
    t = fp.manifest.targets
    return int(t.n_calibration), int(t.n_sealed)


def _stats(manifest: Any, elapsed: float) -> GenerationStats:
    rejections = {str(cid): int(stats.violations) for cid, stats in manifest.constraints.items()}
    return GenerationStats(
        rows=int(manifest.n_rows),
        seed=int(manifest.seed),
        acceptance_rate=float(manifest.acceptance_rate),
        rule_rejections=rejections,
        notes=[str(n) for n in manifest.notes],
        seconds=float(manifest.wall_time_s or elapsed),
    )


def validate(
    fp: Fingerprint,
    table: pl.DataFrame,
    *,
    holdout: pl.DataFrame | None = None,
    sensitivity: str = "standard",
) -> ValidationReport:
    """Validate a table against a fingerprint (optionally with real holdout rows)."""
    return ectype.validate(fp, table, holdout=holdout, sensitivity=sensitivity)


def compare(a: Fingerprint, b: Fingerprint, *, sensitivity: str = "standard") -> DriftReport:
    """Drift of ``b`` (candidate) against ``a`` (reference), from the fingerprints alone."""
    return ectype.compare(a, b, sensitivity=sensitivity)


# ---------------------------------------------------------------------------------------------
# Engine errors -> one actionable message
# ---------------------------------------------------------------------------------------------

# Real-data rule (read from the engine source, ectype 0.1.0):
#
# * PolicyError messages name the policy argument and the known policies; no data.
# * ProfilingError messages name columns, dtypes, row counts and override fields. A few embed
#   text we cannot vouch for (``invalid override ...: {pydantic error}`` echoes the override
#   value; the entity-group messages embed detector reasons). Only the templates listed in
#   _SAFE_PROFILING below are kept; any other ProfilingError gets the generic message.
# * ExpressionError / ConstraintError raised while profiling come from the expressions the
#   caller passed (constraints, derived). Their first line names the offending token or column;
#   the following lines echo the whole expression with a caret. The profiler also writes
#   expressions of its own from the data (computed columns carry category labels and cut
#   points), so if one of those ever failed the echo would quote cell values: with real data we
#   keep only the first line, clipped, and never the echo.
# * Every other engine error on a real-data path (GenerationError, FingerprintError,
#   ScenarioError ...) is not expected there and gets the generic message.
# * Non-engine exceptions (parser errors from reading a table, which do quote cells) return
#   None: the caller treats them as unreadable input or internal errors.
_SAFE_PROFILING = (
    re.compile(r"^cannot fit a fingerprint to (an empty table|a table with \d+ row\(s\))"),
    re.compile(r"^cannot profile an empty frame \(shape \(\d+, \d+\)\)$"),
    re.compile(r"^column '[^']*' has no non-null values to model$"),
    re.compile(r"^override for unknown column '[^']*'; columns are \[.*\]$"),
    re.compile(r"^override for '[^']*' must be a dict, got \w+$"),
    re.compile(r"^override for '[^']*' has unknown or forbidden fields \[.*\]; allowed: \[.*\]$"),
    re.compile(r"^overrides must be a dict of column name -> dict of fields$"),
    re.compile(r"^invalid override for column '[^']*': (a|the role|an?) [^:]*$"),
    re.compile(r"^cannot pseudonymise column '[^']*': "),
    re.compile(r"^column '[^']*' (\(\w+\) )?cannot have the role '(pseudonym|reference)'"),
    re.compile(r"^duplicate column names: \[.*\]$"),
)

_GENERIC_REAL = "{label} Details are withheld because they can quote cell values of your table."


def _label(exc: BaseException) -> str:
    kind = type(exc).__name__
    if kind == "AuthoringError":
        return "Spec error:"
    if isinstance(exc, ectype.ExpressionError):
        return "Expression error:"
    if isinstance(exc, ectype.ConstraintError):
        return "Rule error:"
    if isinstance(exc, ectype.GenerationError):
        return "Generation failed:"
    if isinstance(exc, ectype.VersionError):
        return "Unsupported fingerprint version:"
    if isinstance(exc, ectype.FingerprintError):
        return "Not a valid fingerprint:"
    if isinstance(exc, ectype.PolicyError):
        return "Policy error:"
    if isinstance(exc, ectype.ProfilingError):
        return "Profiling failed:"
    if isinstance(exc, ectype.ScenarioError):
        return "Scenario error:"
    return "Engine error:"


def _fix(exc: BaseException, text: str) -> str:
    """The obvious next step for a known failure, or ''."""
    if "rejection rounds" in text and "acceptance rate" in text:
        return ("The rules reject almost every drawn row; loosen or remove the rule named "
                "above, or check that it agrees with the column's range.")
    if "contradictory correlation" in text:
        return "Weaken or remove one of the conflicting correlations named above."
    if isinstance(exc, ectype.VersionError):
        return (f"This engine (ectype {ENGINE_VERSION}) reads fingerprint format "
                f"{FORMAT_VERSION}; re-create the fingerprint with this engine.")
    if isinstance(exc, ectype.FingerprintError):
        if "not found" in text:
            return "Check the path."
        return ("The file is not a valid .dfp or was changed after it was written; re-create "
                "it with profile_table or create_table_from_spec.")
    if isinstance(exc, ectype.ExpressionError) or (
            not isinstance(exc, ectype.ProfilingError) and "unknown column" in text):
        return "Fix the expression: use column names of the table and the documented functions."
    return ""


def _flat(text: str) -> str:
    return " ".join(text.split())


def _clip(text: str, limit: int = _MESSAGE_LIMIT) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def error_message(exc: BaseException, *, real_data: bool) -> str | None:
    """One actionable message for an engine exception, or ``None`` for any other exception.

    ``real_data=True`` when the error arose while reading or profiling a user's real table: the
    message is then built so that it cannot quote cell values (see the rules above).
    """
    if not isinstance(exc, ectype.EctypeError):
        return None
    label = _label(exc)
    raw = str(exc)
    if real_data:
        first = raw.strip().splitlines()[0].strip() if raw.strip() else ""
        if isinstance(exc, ectype.PolicyError):
            body = _flat(raw)
        elif isinstance(exc, ectype.ProfilingError) and any(p.search(first)
                                                             for p in _SAFE_PROFILING):
            body = first
        elif isinstance(exc, (ectype.ExpressionError, ectype.ConstraintError)):
            body = _clip(re.sub(r"\s*\(at position \d+\)\s*$", "", first), 300)
            body += " (the expression itself is not repeated)"
        else:
            generic = _GENERIC_REAL.format(label=f"{label[:-1]} ({type(exc).__name__}).")
            fix = _fix(exc, "")  # fixes that do not depend on the message text are safe
            return generic + (f" {fix}" if fix else "")
        fix = _fix(exc, body)
        return _clip(f"{label} {body}" + (f" {fix}" if fix else ""))
    body = raw.strip() or type(exc).__name__
    # keep the expression echo and caret on their own lines (they point at the mistake)
    lines = [ln.rstrip() for ln in body.splitlines() if ln.strip()]
    body = lines[0] if len(lines) == 1 else "\n".join([lines[0], *lines[1:3]])
    fix = _fix(exc, raw)
    return _clip(f"{label} {body}" + (f"\n{fix}" if fix and "\n" in body else
                                         f" {fix}" if fix else ""))
