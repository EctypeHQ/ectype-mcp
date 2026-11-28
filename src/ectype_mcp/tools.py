"""The seven tools: descriptions, input schemas, annotations and orchestration.

Each tool validates its arguments, confines every path through the sandbox, runs the engine work
in a worker thread while holding the server's job limiter (one heavy job at a time), writes its
outputs atomically, and returns a small structured result. Errors a model can fix become
``ToolError`` messages; nothing from a user's table is quoted in a result or an error.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

import anyio
import anyio.to_thread
import polars as pl
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.tools import Tool
from mcp.types import CallToolResult, ToolAnnotations
from pydantic import BaseModel, Field, WithJsonSchema

from ectype_mcp import engine, summaries
from ectype_mcp.config import Settings
from ectype_mcp.errors import InputError, LimitError, UserFacingError, unreadable_table
from ectype_mcp.results import capped, tool_result
from ectype_mcp.sandbox import (
    FINGERPRINT_SUFFIXES,
    SPEC_SUFFIXES,
    TABLE_INPUT_SUFFIXES,
    TABLE_OUTPUT_SUFFIXES,
    OutputBatch,
    Sandbox,
)
from ectype_mcp.spec import (
    SPEC_SCHEMA,
    ParsedSpec,
    SpecCheck,
    SpecStatus,
    parse_spec,
    spec_checks,
    spec_status,
)

log = logging.getLogger(__name__)
T = TypeVar("T")

MAX_COLUMNS_LISTED = 60
REDRAW_NOTE_BELOW = 0.9  # acceptance rate under which the result says rows were redrawn

# ---------------------------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------------------------


class ColumnOut(BaseModel):
    name: str
    dtype: str


class CreateTableResult(BaseModel):
    summary: str
    spec_status: SpecStatus
    output_path: str
    fingerprint_path: str
    rows: int
    seed: int
    columns: list[ColumnOut]
    columns_omitted: int
    validation: summaries.ValidationSummary
    checks: list[SpecCheck]
    checks_omitted: int
    notes: list[str]


class ProfileResult(BaseModel):
    fingerprint_path: str
    targets: str
    table: summaries.TableDescription
    notes: list[str]


class GenerateResult(BaseModel):
    summary: str
    spec_status: SpecStatus | None  # None for a fingerprint fitted to real data (no spec)
    output_path: str
    fingerprint_path: str
    origin: Literal["authored", "fitted"]
    rows: int
    seed: int
    columns: list[ColumnOut]
    columns_omitted: int
    checks: list[SpecCheck]
    checks_omitted: int
    notes: list[str]


class ValidateResult(BaseModel):
    fingerprint_path: str
    table_path: str
    holdout_path: str | None
    validation: summaries.ValidationSummary


class CompareResult(BaseModel):
    reference_path: str
    candidate_path: str
    drift: summaries.DriftSummary


class DescribeResult(BaseModel):
    table_path: str
    table: summaries.TableDescription


class InspectResult(BaseModel):
    fingerprint_path: str
    fingerprint: summaries.FingerprintInfo


# ---------------------------------------------------------------------------------------------
# descriptions (what a model reads cold; every example here is exercised by the tests)
# ---------------------------------------------------------------------------------------------

EXAMPLE_SPEC: dict[str, Any] = {
    "name": "orders",
    "columns": [
        {"name": "order_id", "type": "identifier", "kind": "int_sequence"},
        {"name": "customer_id", "type": "numeric", "dist": "uniform", "lo": 0.5, "hi": 5000.5,
         "decimals": 0, "dtype": "Int64"},
        {"name": "order_date", "type": "datetime", "start": "2024-01-01", "end": "2024-12-31"},
        {"name": "ship_date", "type": "datetime", "start": "2024-01-02", "end": "2025-01-07"},
        {"name": "quantity", "type": "numeric", "dist": "negbinom", "mean": 1.5, "r": 3,
         "shift": 1},
        {"name": "unit_price", "type": "numeric", "dist": "lognormal", "mu": 3.4, "sigma": 0.6,
         "decimals": 2},
        {"name": "channel", "type": "categorical", "probs": {"web": 0.7, "store": 0.3}},
        {"name": "returned", "type": "boolean", "p": 0.03},
    ],
    "derived": {"total": "round(quantity * unit_price, 2)"},
    "constraints": ["date_diff_days(ship_date, order_date) >= 1",
                    "date_diff_days(ship_date, order_date) <= 7"],
    "correlations": [{"columns": ["quantity", "unit_price"], "rho": -0.3}],
}

CREATE_DESCRIPTION = (
    "Create a realistic synthetic table from a short spec, with no real data. Use it instead of "
    "writing NumPy code to invent data: one call writes the rows (.csv or .parquet), saves the "
    "table's fingerprint (.dfp) beside them for more rows later (generate_rows), and checks the "
    "rows. Same spec and seed give the same file. Read summary and spec_status first: matches "
    "(every check passes), differs (a check no rule explains is off: fix the spec), or "
    "rules_shifted (only columns that rules use differ; their checks, marked by_rules, say "
    "what value to state instead). checks compares each column and correlation with your "
    "spec; validation confirms the structure and that every rule holds on every row. Rows are "
    "random draws, so shares land within sampling noise (about 2 to 3 points either way at "
    "1,000 rows), not exactly.\n\n"
    "Example spec:\n" + json.dumps(EXAMPLE_SPEC, separators=(",", ":")) + "\n\n"
    "Recipes:\n"
    "- Whole numbers spread evenly from 1 to N (a key that repeats, like customers over "
    "orders): uniform lo 0.5, hi N+0.5, decimals 0, dtype Int64 (lo 1, hi N gives 1 and N half "
    "the weight). Whole numbers 1 to 5 with fewer at each higher value: beta a 1, b 2, lo 0.5, "
    "hi 5.5, decimals 0, dtype Int64 (shares about 0.36, 0.28, 0.20, 0.12, 0.04; b 3 is "
    "steeper).\n"
    "- Date some days after another: give both ranges and bound date_diff_days(later, earlier) "
    "with two rules, as above (most drawn rows are redrawn; that is expected). For hours, "
    "date_diff_days gives fractions of a day (1 hour = 0.0417).\n"
    "- Hourly or daily readings: timestamps are continuous (to the microsecond), so use a Date "
    "column plus an hour column (uniform lo -0.5, hi 23.5, decimals 0, dtype Int64).\n"
    "- Value present for only some rows (churn_date for 20% of accounts): give churn_date "
    "missing 0.8 and derive the flag from it: {\"churned\": \"is_not_null(churn_date)\"}. A "
    "rule on that column (churn_date after signup_date) removes some filled rows, so lower "
    "missing until the checks show the share you want.\n"
    "- A number that rises with another: a correlation (no extra column). A number set by a "
    "category (price by plan): derived \"lookup(plan, 'free', 0, 'pro', 29, 'enterprise', "
    "299)\"; to spread it, multiply by a numeric factor column (lognormal mu 0, sigma 0.2), "
    "which stays in the output. lookup without a default gives an empty value for keys it "
    "does not list, so \"round(2.5 + 1.2 * km, 2) * lookup(status, 'done', 1)\" is empty for "
    "other statuses.\n"
    "- A flag that makes another column larger or rarer (fraud amounts, card-not-present): a "
    "correlation with method latent, about 0.3 to 0.7; checks show the effect as medians or "
    "shares for each flag value.\n"
    "- Counts: poisson, or negbinom for more spread; negbinom shift 1 makes the minimum 1 "
    "(the mean is then mean + 1).\n"
    "Rules redraw the rows that break them, which can change the shares of the columns they "
    "use; those checks are marked by_rules and suggest a value to state instead (follow one only "
    "if the stated value was your target, not a value you chose to make a rule work). A rule "
    "passes when a value it uses is empty, and rules may use derived columns. Flags are "
    "true/false in expressions: \"discontinued implies stock == 0\", \"not churned\". An empty "
    "input makes a derived value empty. When a check is off, adjust the spec and call again "
    "with overwrite true.\n"
    "Dates (YYYY-MM-DD) give a Date column from start to end; timestamps "
    "(YYYY-MM-DDTHH:MM:SS) give times from start up to end.\n"
    "Expressions (derived and constraints): + - * / %, == != < <= > >=, and, or, not, "
    "x in [...], round(x, n), abs, min, max, floor, ceil, log, exp, sqrt, coalesce, is_null, "
    "is_not_null, year, quarter, month, week, day, weekday (Monday is 1), "
    "date_diff_days(a, b) = days from b to a, lookup(x, key1, value1, ..., [default]), "
    "step(x, v0, cut1, v1, ...) (v1 from cut1 on, cut included). Text in quotes; lookup keys "
    "are numbers or text (not true/false) and its values are literals.\n"
    "Not supported: free text, names, e-mail addresses; exact counts; time series per entity; "
    "hiding helper columns; one table referring to another."
)

PROFILE_DESCRIPTION = (
    "Learn a fingerprint (.dfp) from a real table file so generate_rows can make look-alike rows "
    "of any size. Columns that look personal (names, e-mail addresses, phone numbers, "
    "addresses) become stand-in tokens when their values repeat; nearly unique ones are "
    "regenerated as keys or left out. Unique keys are regenerated and rare categories are "
    "pooled. Returns the fingerprint path and the table's structure: column types and roles, "
    "which columns look personal, and relationships found between columns. No cell value of the "
    "table appears in the result. Optional: rules every generated row must obey (constraints), "
    "computed columns (derived), columns to leave out or to treat as personal."
)

GENERATE_DESCRIPTION = (
    "Generate rows from a fingerprint (.dfp) into a .csv or .parquet file. Rows follow the "
    "fingerprint's distributions, relationships and rules; unique keys are fresh. Same "
    "fingerprint, rows and seed give the same file. For a fingerprint made from a spec, the "
    "result also compares the rows with the spec."
)

VALIDATE_DESCRIPTION = (
    "Check a table file against a fingerprint (.dfp): structure and dtypes, every rule on every "
    "row, and statistics held back from the generator (sealed targets, the evidence; "
    "calibration targets are the ones it was tuned on). Optionally pass real rows the "
    "fingerprint was not made from as holdout_path for an independent check. Returns passed "
    "true or false with the main reasons. In worst_targets, d/tol above 1 means one statistic "
    "is outside its own tolerance; the verdict allows for a few such chance misses among many "
    "targets. Writes nothing."
)

COMPARE_DESCRIPTION = (
    "Compare two fingerprints (.dfp) for drift, without any data: which columns and pairs of "
    "columns changed beyond sampling noise, and any change of schema. reference_path is the "
    "baseline. Returns verdict no_drift, drift or inconclusive. Writes nothing."
)

DESCRIBE_DESCRIPTION = (
    "Describe a table file without returning any of its rows or values: row count, each "
    "column's type, role, share of empty cells and number of distinct values, which columns look "
    "personal, keys, and relationships between columns (orderings, totals, computed columns, "
    "groups). Writes nothing. Takes a few seconds per 100,000 rows."
)

INSPECT_DESCRIPTION = (
    "Show what a fingerprint (.dfp) holds: whether it came from a spec or a real table, its "
    "columns, rules and relationships, and, for one made from a spec, the spec itself (edit it "
    "and call create_table_from_spec again). Writes nothing."
)

# ---------------------------------------------------------------------------------------------
# argument types (descriptions appear in each tool's input schema)
# ---------------------------------------------------------------------------------------------

OutputPath = Annotated[str, Field(description=(
    "File to write: .csv or .parquet. Absolute, or relative to the first allowed folder."))]
Rows = Annotated[int, Field(ge=1, description="Number of rows to write.")]
Seed = Annotated[int, Field(ge=0, le=2**32 - 1,
                            description="Random seed; the same seed gives the same rows.")]
Overwrite = Annotated[bool, Field(description="Replace files that already exist.")]
FingerprintIn = Annotated[str, Field(description="A fingerprint file (.dfp).")]
TableIn = Annotated[str, Field(description=(
    "A table file: .csv, .tsv, .parquet, .arrow, .feather, .ipc, .json, .ndjson or .jsonl."))]
Sensitivity = Annotated[Literal["strict", "standard", "lenient"], Field(description=(
    "How readily a difference counts: strict flags more, lenient only clear differences."))]
SpecArg = Annotated[dict[str, Any] | None, WithJsonSchema(SPEC_SCHEMA), Field(description=(
    "The table spec (see the tool description). Give spec or spec_path."))]

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True,
                         open_world_hint=False)

# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


@dataclass
class ServerState:
    settings: Settings
    sandbox: Sandbox
    _limiter: anyio.CapacityLimiter | None = None

    @property
    def limiter(self) -> anyio.CapacityLimiter:
        if self._limiter is None:  # created lazily, inside the event loop
            self._limiter = anyio.CapacityLimiter(1)
        return self._limiter


async def _thread(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    return await anyio.to_thread.run_sync(functools.partial(fn, *args, **kwargs))


def _fail(exc: BaseException, *, real_data: bool,
          rules: tuple[str, ...] = ()) -> ToolError:
    """Translate an exception into a ToolError the model can act on; re-raise the unexpected.

    ``rules`` are the spec's constraints in order: the engine names them user_1, user_2, ...,
    which the agent never wrote, so the message names them by their expression instead."""
    if isinstance(exc, ToolError):
        return exc
    if isinstance(exc, UserFacingError):
        return ToolError(str(exc))
    message = engine.error_message(exc, real_data=real_data)
    if message is None:
        raise exc
    if rules:
        def name(match: re.Match[str]) -> str:
            k = int(match.group(1))
            return f'rule {k} "{rules[k - 1]}"' if 0 < k <= len(rules) else match.group(0)

        message = re.sub(r"'?\buser_(\d+)\b'?", name, message)
        if "cannot generate data" in message:
            message += (" (The engine draws a reference sample, 10,000 rows by default, to "
                        "build the fingerprint; the counts above are for that sample, not your "
                        "rows.)")
    return ToolError(message)


def _read_user_table(path: Path, label: str) -> pl.DataFrame:
    """Read a user's table. Parser messages can quote cells, so they go to stderr only."""
    try:
        return engine.read_table(path)
    except engine.EngineFailure:
        raise
    except Exception as exc:  # noqa: BLE001 - any parser failure becomes the same safe message
        log.warning("could not read %s: %s: %s", path, type(exc).__name__, exc)
        raise unreadable_table(label) from None


_SIMPLE_DTYPES: dict[str, Any] = {
    "Int8": pl.Int8, "Int16": pl.Int16, "Int32": pl.Int32, "Int64": pl.Int64,
    "UInt8": pl.UInt8, "UInt16": pl.UInt16, "UInt32": pl.UInt32, "UInt64": pl.UInt64,
    "Float32": pl.Float32, "Float64": pl.Float64, "String": pl.String, "Utf8": pl.String,
    "Boolean": pl.Boolean, "Date": pl.Date,
}
_DATETIME = re.compile(r"^Datetime\(time_unit='(ms|us|ns)', time_zone=(None|'[^']*')\)$")


def _polars_dtype(text: str) -> Any | None:
    """A polars dtype for a manifest dtype string, or None when unknown (then inferred)."""
    if text in _SIMPLE_DTYPES:
        return _SIMPLE_DTYPES[text]
    match = _DATETIME.match(text)
    if match:
        zone = None if match.group(2) == "None" else match.group(2).strip("'")
        return pl.Datetime(match.group(1), zone)  # type: ignore[arg-type]
    return None


def _read_rows_like(fp: engine.Fingerprint, path: Path, label: str) -> pl.DataFrame:
    """Read rows to validate. A CSV is read with the fingerprint's dtypes: re-inferring them
    turns labels such as "001" into integers and fails the structural check for no reason."""
    if path.suffix.lower() not in (".csv", ".tsv"):
        return _read_user_table(path, label)
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    try:
        header = pl.read_csv(path, separator=sep, n_rows=0).columns
        wanted = engine.output_dtypes(fp)
        overrides = {c: d for c in header if c in wanted
                     and (d := _polars_dtype(wanted[c])) is not None}
        return pl.read_csv(path, separator=sep, schema_overrides=overrides,
                           try_parse_dates=True, infer_schema_length=10_000)
    except Exception as exc:  # noqa: BLE001 - parser messages can quote cells
        log.info("typed CSV read of %s failed (%s); falling back to inference",
                 path, type(exc).__name__)
        return _read_user_table(path, label)


def _check_rows(rows: int, columns: int, settings: Settings) -> None:
    limits = settings.limits
    if rows > limits.max_rows:
        raise LimitError(f"rows={rows:,} is over this server's limit of {limits.max_rows:,} rows "
                         f"per call. Ask for fewer rows, or call again for another part with a "
                         f"different seed.")
    if rows * max(columns, 1) > limits.max_cells:
        most = max(limits.max_cells // max(columns, 1), 1)
        raise LimitError(f"{rows:,} rows x {columns} columns is over this server's limit of "
                         f"{limits.max_cells:,} cells per call. Ask for at most {most:,} rows.")


def _columns(df: pl.DataFrame) -> tuple[list[ColumnOut], int]:
    cols = [ColumnOut(name=n, dtype=str(t)) for n, t in df.schema.items()]
    return capped(cols, MAX_COLUMNS_LISTED)


def _summary(rows: int, out: Path, checks: list[SpecCheck], omitted: int,
             validation: summaries.ValidationSummary | None, fp_out: Path | None) -> str:
    """One line an agent can act on without reading the rest."""
    text = f"Wrote {rows:,} rows to {out}"
    text += f" and the fingerprint to {fp_out}." if fp_out is not None else "."
    total = len(checks) + omitted
    off = [c for c in checks if not c.ok and not c.by_rules]
    shifted = [c for c in checks if not c.ok and c.by_rules]
    if total:
        if not off and not shifted:
            text += (" The check matches the spec." if total == 1
                     else f" All {total} checks match the spec.")
        elif off:
            first = off[0]
            text += (f" {len(off)} of {total} checks are off; first: {first.item} asked "
                     f"{first.asked}, got {first.got}. Adjust the spec and call again with "
                     f"overwrite true.")
        else:
            rest = total - len(shifted)
            text += (f" The other {rest} checks match." if rest > 1 else
                     " The other check matches." if rest == 1 else "")
        if shifted:
            listed = "; ".join(f"{c.item} asked {c.asked}, got {c.got}" for c in shifted[:2])
            more = f" (+{len(shifted) - 2} more)" if len(shifted) > 2 else ""
            text += (f" Rules shifted {len(shifted)} stated value(s): {listed}{more}. If the "
                     f"outcome matters, use the suggested values and call again.")
    if validation is not None:
        text += (" Validation passed." if validation.passed else
                 " Validation failed: " + (validation.failure_reasons[0]
                                           if validation.failure_reasons else "see validation")
                 + ".")
    return text


def _redraw_note(stats: engine.GenerationStats, rules: int,
                 checks: list[SpecCheck] | None = None) -> list[str]:
    if rules == 0 or stats.acceptance_rate >= REDRAW_NOTE_BELOW:
        return []
    share = 1.0 - stats.acceptance_rate
    note = f"{share:.0%} of the rows drawn broke a rule and were redrawn"
    if checks is None:
        return [note + "; this can shift the columns the rules use."]
    if any(not c.ok and c.by_rules for c in checks):
        return [note + ", which shifted the columns the rules use (checks with by_rules)."]
    return [note + "; the columns still match the spec."]


def _load_spec_file(state: ServerState, spec_path: str) -> Any:
    path = state.sandbox.input_file(spec_path, what="spec_path", suffixes=SPEC_SUFFIXES,
                                    max_bytes=state.settings.limits.max_spec_bytes)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise InputError(f"spec_path '{spec_path}' is not valid UTF-8 JSON ({type(exc).__name__}"
                         f" at {getattr(exc, 'pos', '?')}). Fix the file, or pass the spec "
                         f"inline as spec.") from None




# ---------------------------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------------------------


def build_tools(state: ServerState) -> list[Tool]:
    """The seven tools, in the order a model should consider them."""
    settings = state.settings
    sandbox = state.sandbox
    max_chars = settings.limits.max_result_chars

    async def create_table_from_spec(
        output_path: OutputPath,
        ctx: Context,
        spec: SpecArg = None,
        spec_path: Annotated[str | None, Field(description=(
            "A .json file holding the spec, instead of spec. Handy for editing and "
            "re-running."))] = None,
        rows: Rows = 1000,
        seed: Seed = 0,
        fingerprint_path: Annotated[str | None, Field(description=(
            "Where to save the fingerprint (.dfp). Default: output_path with .dfp."))] = None,
        overwrite: Overwrite = False,
    ) -> Annotated[CallToolResult, CreateTableResult]:
        rules: tuple[str, ...] = ()
        try:
            if (spec is None) == (spec_path is None):
                raise InputError("Give exactly one of spec (the spec object) or spec_path (a "
                                 ".json file holding it).")
            out = sandbox.output_file(output_path, what="output_path",
                                      suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=overwrite)
            raw = spec if spec is not None else _load_spec_file(state, str(spec_path))
            parsed = parse_spec(raw, limits=settings.limits, default_name=out.stem)
            rules = parsed.constraints
            _check_rows(rows, parsed.output_columns, settings)
            fp_out = (sandbox.output_file(fingerprint_path, what="fingerprint_path",
                                          suffixes=FINGERPRINT_SUFFIXES, overwrite=overwrite)
                      if fingerprint_path else
                      sandbox.output_file(str(sandbox.sibling(out, ".dfp")),
                                          what="fingerprint_path (output_path with .dfp)",
                                          suffixes=FINGERPRINT_SUFFIXES, overwrite=overwrite))
            async with state.limiter:
                await ctx.report_progress(1, 4, "Building the fingerprint from the spec")
                fp = await _thread(engine.author, parsed.engine_spec)
                await ctx.report_progress(2, 4, f"Generating {rows:,} rows")
                df, stats = await _thread(engine.generate, fp, rows=rows, seed=seed)
                await ctx.report_progress(3, 4, "Checking the rows")
                report = await _thread(engine.validate, fp, df)
                checks, omitted, notes = await _thread(spec_checks, parsed, df)
                await ctx.report_progress(4, 4, "Writing files")
                await _thread(_write_outputs, overwrite, [(out, df), (fp_out, fp)])
        except Exception as exc:  # noqa: BLE001
            raise _fail(exc, real_data=False, rules=rules) from None
        columns, cols_omitted = _columns(df)
        validation = summaries.summarize_validation(report)
        result = CreateTableResult(
            summary=_summary(df.height, out, checks, omitted, validation, fp_out),
            spec_status=spec_status(checks),
            output_path=str(out), fingerprint_path=str(fp_out), rows=df.height, seed=seed,
            columns=columns, columns_omitted=cols_omitted, validation=validation,
            checks=checks, checks_omitted=omitted,
            notes=_redraw_note(stats, len(parsed.constraints), checks) + list(parsed.notes)
            + notes)
        return tool_result(result, max_chars=max_chars)

    async def profile_table(
        table_path: TableIn,
        ctx: Context,
        fingerprint_path: Annotated[str | None, Field(description=(
            "Where to save the fingerprint (.dfp). Default: table_path with .dfp."))] = None,
        constraints: Annotated[list[str] | None, Field(description=(
            "Rules every generated row must obey, e.g. [\"start_date <= end_date\"]."))] = None,
        derived: Annotated[dict[str, str] | None, Field(description=(
            "Columns computed from others: {column: expression}, e.g. "
            "{\"total\": \"round(quantity * price, 2)\"}."))] = None,
        exclude_columns: Annotated[list[str] | None, Field(description=(
            "Columns to leave out of the fingerprint and of generated rows."))] = None,
        personal_columns: Annotated[list[str] | None, Field(description=(
            "Columns to replace with stand-in tokens even if they do not look personal."))] = None,
        joint: Annotated[Literal["gaussian_copula", "chain_copula"], Field(description=(
            "How columns move together: gaussian_copula (fast) or chain_copula (closest to "
            "the source, slower on wide tables)."))] = "gaussian_copula",
        policy: Annotated[Literal["standard", "strict"], Field(description=(
            "Disclosure policy: strict pools more rare values and stores coarser "
            "statistics."))] = "standard",
        overwrite: Overwrite = False,
    ) -> Annotated[CallToolResult, ProfileResult]:
        try:
            table = sandbox.input_file(table_path, what="table_path",
                                       suffixes=TABLE_INPUT_SUFFIXES,
                                       max_bytes=settings.limits.max_input_bytes)
            fp_out = (sandbox.output_file(fingerprint_path, what="fingerprint_path",
                                          suffixes=FINGERPRINT_SUFFIXES, overwrite=overwrite)
                      if fingerprint_path else
                      sandbox.output_file(str(sandbox.sibling(table, ".dfp")),
                                          what="fingerprint_path (table_path with .dfp)",
                                          suffixes=FINGERPRINT_SUFFIXES, overwrite=overwrite))
            async with state.limiter:
                await ctx.report_progress(1, 3, "Reading the table")
                df = await _thread(_read_user_table, table, "table_path")
                overrides = _overrides(df, exclude_columns, personal_columns)
                await ctx.report_progress(2, 3, "Learning the fingerprint")
                fp = await _thread(engine.profile, df, name=table.stem, policy=policy,
                                   joint=joint, constraints=list(constraints or ()),
                                   derived=dict(derived or {}), overrides=overrides)
                await ctx.report_progress(3, 3, "Writing the fingerprint")
                await _thread(_write_outputs, overwrite, [(fp_out, fp)])
        except Exception as exc:  # noqa: BLE001
            raise _fail(exc, real_data=True) from None
        calibration, sealed = engine.targets_count(fp)
        result = ProfileResult(
            fingerprint_path=str(fp_out), targets=f"{calibration} calibration + {sealed} sealed",
            table=summaries.describe(fp, mask=True),
            notes=["Generate rows with generate_rows; check them with validate_rows."])
        return tool_result(result, max_chars=max_chars)

    async def generate_rows(
        fingerprint_path: FingerprintIn,
        output_path: OutputPath,
        ctx: Context,
        rows: Rows = 1000,
        seed: Seed = 0,
        overwrite: Overwrite = False,
    ) -> Annotated[CallToolResult, GenerateResult]:
        real_data = True  # until the fingerprint is known to come from a spec
        try:
            fp_in = sandbox.input_file(fingerprint_path, what="fingerprint_path",
                                       suffixes=FINGERPRINT_SUFFIXES,
                                       max_bytes=settings.limits.max_fingerprint_bytes)
            out = sandbox.output_file(output_path, what="output_path",
                                      suffixes=TABLE_OUTPUT_SUFFIXES, overwrite=overwrite)
            _check_rows(rows, 1, settings)
            async with state.limiter:
                fp = await _thread(engine.load_fingerprint, fp_in)
                origin = engine.origin(fp)
                real_data = origin != "authored"
                _check_rows(rows, engine.column_count(fp), settings)
                await ctx.report_progress(1, 3, f"Generating {rows:,} rows")
                df, stats = await _thread(engine.generate, fp, rows=rows, seed=seed)
                checks: list[SpecCheck] = []
                omitted = 0
                notes: list[str] = []
                parsed = _authored(fp, out.stem) if origin == "authored" else None
                if parsed is not None:
                    await ctx.report_progress(2, 3, "Comparing the rows with the spec")
                    checks, omitted, notes = await _thread(spec_checks, parsed, df)
                await ctx.report_progress(3, 3, "Writing the file")
                await _thread(_write_outputs, overwrite, [(out, df)])
        except Exception as exc:  # noqa: BLE001
            raise _fail(exc, real_data=real_data) from None
        columns, cols_omitted = _columns(df)
        rules = len(parsed.constraints) if parsed is not None else engine.rule_count(fp)
        if parsed is not None:
            summary_text = _summary(df.height, out, checks, omitted, None, None)
        else:
            summary_text = (f"Wrote {df.height:,} rows to {out} from a fingerprint fitted to "
                            f"real data. Check them with validate_rows.")
        result = GenerateResult(
            summary=summary_text,
            spec_status=spec_status(checks) if parsed is not None else None,
            output_path=str(out), fingerprint_path=str(fp_in), origin=origin, rows=df.height,
            seed=seed, columns=columns, columns_omitted=cols_omitted, checks=checks,
            checks_omitted=omitted,
            notes=_redraw_note(stats, rules, checks if parsed is not None else None) + notes)
        return tool_result(result, max_chars=max_chars)

    async def validate_rows(
        fingerprint_path: FingerprintIn,
        table_path: TableIn,
        ctx: Context,
        holdout_path: Annotated[str | None, Field(description=(
            "Optional real rows that the fingerprint was not made from, for an independent "
            "check."))] = None,
        sensitivity: Sensitivity = "standard",
    ) -> Annotated[CallToolResult, ValidateResult]:
        try:
            limits = settings.limits
            fp_in = sandbox.input_file(fingerprint_path, what="fingerprint_path",
                                       suffixes=FINGERPRINT_SUFFIXES,
                                       max_bytes=limits.max_fingerprint_bytes)
            table = sandbox.input_file(table_path, what="table_path",
                                       suffixes=TABLE_INPUT_SUFFIXES,
                                       max_bytes=limits.max_input_bytes)
            holdout = (sandbox.input_file(holdout_path, what="holdout_path",
                                          suffixes=TABLE_INPUT_SUFFIXES,
                                          max_bytes=limits.max_input_bytes)
                       if holdout_path else None)
            async with state.limiter:
                fp = await _thread(engine.load_fingerprint, fp_in)
                await ctx.report_progress(1, 2, "Reading the rows")
                df = await _thread(_read_rows_like, fp, table, "table_path")
                hold = (await _thread(_read_rows_like, fp, holdout, "holdout_path")
                        if holdout is not None else None)
                await ctx.report_progress(2, 2, "Validating")
                report = await _thread(engine.validate, fp, df, holdout=hold,
                                       sensitivity=sensitivity)
        except Exception as exc:  # noqa: BLE001
            raise _fail(exc, real_data=True) from None
        result = ValidateResult(
            fingerprint_path=str(fp_in), table_path=str(table),
            holdout_path=str(holdout) if holdout is not None else None,
            validation=summaries.summarize_validation(report))
        return tool_result(result, max_chars=max_chars)

    async def compare_fingerprints(
        reference_path: Annotated[str, Field(description="The baseline fingerprint (.dfp).")],
        candidate_path: Annotated[str, Field(description="The fingerprint to compare (.dfp).")],
        sensitivity: Sensitivity = "standard",
    ) -> Annotated[CallToolResult, CompareResult]:
        try:
            limits = settings.limits
            a_path = sandbox.input_file(reference_path, what="reference_path",
                                        suffixes=FINGERPRINT_SUFFIXES,
                                        max_bytes=limits.max_fingerprint_bytes)
            b_path = sandbox.input_file(candidate_path, what="candidate_path",
                                        suffixes=FINGERPRINT_SUFFIXES,
                                        max_bytes=limits.max_fingerprint_bytes)
            async with state.limiter:
                a = await _thread(engine.load_fingerprint, a_path)
                b = await _thread(engine.load_fingerprint, b_path)
                report = await _thread(engine.compare, a, b, sensitivity=sensitivity)
        except Exception as exc:  # noqa: BLE001
            raise _fail(exc, real_data=True) from None
        result = CompareResult(reference_path=str(a_path), candidate_path=str(b_path),
                               drift=summaries.summarize_drift(report))
        return tool_result(result, max_chars=max_chars)

    async def describe_table(
        table_path: TableIn,
        ctx: Context,
    ) -> Annotated[CallToolResult, DescribeResult]:
        try:
            table = sandbox.input_file(table_path, what="table_path",
                                       suffixes=TABLE_INPUT_SUFFIXES,
                                       max_bytes=settings.limits.max_input_bytes)
            async with state.limiter:
                await ctx.report_progress(1, 2, "Reading the table")
                df = await _thread(_read_user_table, table, "table_path")
                await ctx.report_progress(2, 2, "Profiling")
                fp = await _thread(engine.profile, df, name=table.stem)
        except Exception as exc:  # noqa: BLE001
            raise _fail(exc, real_data=True) from None
        result = DescribeResult(table_path=str(table), table=summaries.describe(fp, mask=True))
        return tool_result(result, max_chars=max_chars)

    async def inspect_fingerprint(
        fingerprint_path: FingerprintIn,
    ) -> Annotated[CallToolResult, InspectResult]:
        try:
            fp_in = sandbox.input_file(fingerprint_path, what="fingerprint_path",
                                       suffixes=FINGERPRINT_SUFFIXES,
                                       max_bytes=settings.limits.max_fingerprint_bytes)
            async with state.limiter:
                fp = await _thread(engine.load_fingerprint, fp_in)
        except Exception as exc:  # noqa: BLE001
            raise _fail(exc, real_data=True) from None
        result = InspectResult(fingerprint_path=str(fp_in),
                               fingerprint=summaries.inspect(fp))
        return tool_result(result, max_chars=max_chars)

    specs: list[tuple[Callable[..., Any], str, str, ToolAnnotations]] = [
        (create_table_from_spec, "Create a table from a spec", CREATE_DESCRIPTION, WRITES),
        (profile_table, "Learn a fingerprint from a table", PROFILE_DESCRIPTION, WRITES),
        (generate_rows, "Generate rows from a fingerprint", GENERATE_DESCRIPTION, WRITES),
        (validate_rows, "Validate rows against a fingerprint", VALIDATE_DESCRIPTION, READ_ONLY),
        (compare_fingerprints, "Compare two fingerprints", COMPARE_DESCRIPTION, READ_ONLY),
        (describe_table, "Describe a table", DESCRIBE_DESCRIPTION, READ_ONLY),
        (inspect_fingerprint, "Inspect a fingerprint", INSPECT_DESCRIPTION, READ_ONLY),
    ]
    return [Tool.from_function(fn, title=title, description=description, annotations=annotations,
                               structured_output=True)
            for fn, title, description, annotations in specs]


# ---------------------------------------------------------------------------------------------
# synchronous helpers run in worker threads
# ---------------------------------------------------------------------------------------------


def _write_outputs(overwrite: bool, items: list[tuple[Path, Any]]) -> None:
    """Write tables and fingerprints to temp files, then move them all into place."""
    with OutputBatch(overwrite=overwrite) as batch:
        for dest, obj in items:
            temp = batch.temp_for(dest)
            if isinstance(obj, pl.DataFrame):
                fmt: Literal["csv", "parquet"] = "csv" if dest.suffix.lower() == ".csv" else "parquet"
                engine.write_table(obj, temp, fmt=fmt)
            else:
                engine.save_fingerprint(obj, temp)
        batch.commit()


def _overrides(df: pl.DataFrame, exclude: list[str] | None,
               personal: list[str] | None) -> dict[str, dict[str, str]]:
    known = set(df.columns)
    out: dict[str, dict[str, str]] = {}
    for label, names, role in (("exclude_columns", exclude, "excluded"),
                               ("personal_columns", personal, "pseudonym")):
        for name in names or ():
            if name not in known:
                raise InputError(f"{label}: the table has no column '{name}'. Columns are: "
                                 f"{', '.join(sorted(known)[:50])}.")
            if name in out:
                raise InputError(f"'{name}' is in both exclude_columns and personal_columns; "
                                 f"choose one.")
            out[name] = {"role": role}
    return out


def _authored(fp: engine.Fingerprint, default_name: str) -> ParsedSpec | None:
    """The spec an authored fingerprint was built from, parsed for checks (best effort)."""
    stored = engine.authored_spec(fp)
    if not isinstance(stored, Mapping):
        return None
    try:
        from ectype_mcp.config import Limits

        big = Limits(max_spec_bytes=10**9, max_spec_columns=10**6)
        return parse_spec(dict(stored), limits=big, default_name=default_name)
    except UserFacingError:
        log.info("stored spec could not be parsed for checks; skipping them")
        return None
