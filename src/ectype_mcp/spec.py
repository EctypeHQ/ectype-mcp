"""The table spec: its published JSON Schema, validation with actionable messages, conversion
to the engine's authoring spec, and requested-versus-achieved checks on generated rows.

The spec is the engine's authoring spec (``ectype.authoring.build_from_spec``), so a spec written
for this server also works with ``ectype author``. This module adds what a language model needs
to get it right the first time: a strict schema with enumerated choices, one message per
mistake that names the column and the fix, and a readout of what the generated rows achieved.
Nothing here models data: every rule the rows obey lives in the fingerprint.
"""

from __future__ import annotations

import datetime as dt
import difflib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel

from ectype_mcp.config import Limits
from ectype_mcp.errors import SpecError

ColumnType = Literal["numeric", "categorical", "boolean", "datetime", "identifier"]
COLUMN_TYPES: tuple[str, ...] = ("numeric", "categorical", "boolean", "datetime", "identifier")
DISTS: tuple[str, ...] = ("normal", "lognormal", "gamma", "beta", "uniform", "poisson", "negbinom")
ID_KINDS: tuple[str, ...] = ("int_sequence", "uuid4")
NUMERIC_DTYPES: tuple[str, ...] = ("Int64", "Float64")
DERIVED_DTYPES: tuple[str, ...] = ("Float64", "Int64", "String", "Boolean")
CORR_METHODS: tuple[str, ...] = ("spearman", "latent")
MAX_LABELS = 2_000
MAX_EXPRESSION_CHARS = 2_000

# dist -> canonical parameter names (the engine's), with the defaults it applies
_CANONICAL: dict[str, tuple[str, ...]] = {
    "normal": ("mu", "sigma"),
    "lognormal": ("mu", "sigma", "shift"),
    "gamma": ("a", "scale", "loc"),
    "beta": ("a", "b", "lo", "hi"),
    "uniform": ("lo", "hi"),
    "poisson": ("lam",),
    "negbinom": ("mu", "r", "shift"),
}
_DEFAULTS: dict[str, dict[str, float]] = {
    "lognormal": {"shift": 0.0},
    "gamma": {"loc": 0.0},
    "beta": {"lo": 0.0, "hi": 1.0},
    "negbinom": {"shift": 0.0},
}
# dist -> {accepted key: canonical key}; the first spelling of each is the documented one
_ACCEPTED: dict[str, dict[str, str]] = {
    "normal": {"mean": "mu", "sd": "sigma", "mu": "mu", "sigma": "sigma", "std": "sigma"},
    "lognormal": {"mu": "mu", "sigma": "sigma", "shift": "shift"},
    "gamma": {"shape": "a", "scale": "scale", "loc": "loc", "a": "a"},
    "beta": {"a": "a", "b": "b", "lo": "lo", "hi": "hi"},
    "uniform": {"lo": "lo", "hi": "hi", "low": "lo", "high": "hi"},
    "poisson": {"mean": "lam", "lam": "lam", "lambda": "lam"},
    "negbinom": {"mean": "mu", "r": "r", "shift": "shift", "mu": "mu"},
}
_DOCUMENTED: dict[str, str] = {
    "normal": "mean, sd",
    "lognormal": "mu, sigma (optional shift)",
    "gamma": "shape, scale (optional loc)",
    "beta": "a, b (optional lo, hi; default 0 and 1)",
    "uniform": "lo, hi",
    "poisson": "mean",
    "negbinom": "mean, r (optional shift)",
}
_PARAM_KEYS = sorted({k for m in _ACCEPTED.values() for k in m})
_COMMON_KEYS = {"name", "type"}
_TYPE_KEYS: dict[str, set[str]] = {
    "numeric": {"dist", "params", "decimals", "dtype", "missing", *_PARAM_KEYS},
    "categorical": {"probs", "missing"},
    "boolean": {"p", "missing"},
    "datetime": {"start", "end", "missing"},
    "identifier": {"kind", "start_value"},
}
_TOP_KEYS = {"name", "description", "columns", "derived", "constraints", "correlations", "missing",
             "build"}
_BUILD_KEYS = {"policy", "n_reference", "seed", "sealed_fraction"}

# Hints for keys and values a model is likely to try. Each names the fix.
_LOGNORMAL_HINT = ("lognormal takes mu and sigma of log(value): the median is e^mu (a median of 30 "
                   "is mu = ln(30) = 3.4) and sigma 0.3 to 1.0 sets the right skew. For a given "
                   "mean and sd, gamma is simpler: shape = (mean/sd)^2, scale = sd^2/mean.")
_GAMMA_HINT = ("gamma takes shape and scale: mean = shape * scale and sd = sqrt(shape) * scale, so "
               "shape = (mean/sd)^2 and scale = sd^2/mean.")
_TYPE_HINTS: dict[str, str] = {
    "integer": "use type 'numeric' with dtype 'Int64' (and decimals 0) for whole numbers",
    "int": "use type 'numeric' with dtype 'Int64' (and decimals 0) for whole numbers",
    "float": "use type 'numeric'",
    "number": "use type 'numeric'",
    "decimal": "use type 'numeric' with decimals",
    "date": "use type 'datetime' with start and end (dates like 2024-01-31 give a Date column)",
    "timestamp": "use type 'datetime' with ISO timestamps for start and end",
    "time": "use type 'datetime'",
    "bool": "use type 'boolean' with p",
    "category": "use type 'categorical' with probs {label: share}",
    "enum": "use type 'categorical' with probs {label: share}",
    "string": ("free text is not supported in a spec; use 'categorical' with a few labels, or "
               "'identifier' with kind 'uuid4' for a unique text key"),
    "text": ("free text is not supported in a spec; use 'categorical' with a few labels, or "
             "'identifier' with kind 'uuid4' for a unique text key"),
    "name": ("names, e-mail addresses and other personal text are not supported in a spec; use "
             "'identifier' (kind 'uuid4') for a unique key, or 'categorical' with stand-in labels"),
    "email": ("names, e-mail addresses and other personal text are not supported in a spec; use "
              "'identifier' (kind 'uuid4') for a unique key, or 'categorical' with stand-in labels"),
    "id": "use type 'identifier' with kind 'int_sequence' or 'uuid4'",
    "uuid": "use type 'identifier' with kind 'uuid4'",
    "key": "use type 'identifier' for a unique key",
}
_DIST_HINTS: dict[str, str] = {
    "exponential": "use 'gamma' with shape 1 and scale = the mean",
    "binomial": "use 'negbinom' or 'poisson' for counts, or type 'boolean' for a yes/no column",
    "bernoulli": "use type 'boolean' with p",
    "pareto": "use 'lognormal' with a large sigma (1.0 to 1.5) for a heavy right tail",
    "zipf": "use 'lognormal' with a large sigma (1.0 to 1.5) for a heavy right tail",
    "powerlaw": "use 'lognormal' with a large sigma (1.0 to 1.5) for a heavy right tail",
    "truncnorm": "use 'normal' plus a constraint such as \"x >= 0\"",
    "triangular": "use 'beta' with lo and hi (a = b = 2 peaks in the middle)",
    "constant": "use 'categorical' with a single label, or a derived column",
    "geometric": "use 'negbinom' with r = 1",
    "weibull": "use 'gamma'",
    "integer": "use 'uniform' with decimals 0 and dtype 'Int64', or 'poisson'",
    "int": "use 'uniform' with decimals 0 and dtype 'Int64', or 'poisson'",
    "randint": "use 'uniform' with decimals 0 and dtype 'Int64'",
    "categorical": "use type 'categorical' with probs, not a numeric dist",
}
_KEY_HINTS: dict[str, str] = {
    "values": "categorical takes probs: {label: share}, shares summing to 1",
    "labels": "categorical takes probs: {label: share}, shares summing to 1",
    "categories": "categorical takes probs: {label: share}, shares summing to 1",
    "options": "categorical takes probs: {label: share}, shares summing to 1",
    "weights": "categorical takes probs: {label: share}, shares summing to 1",
    "probabilities": "categorical takes probs: {label: share}, shares summing to 1",
    "probability": "boolean takes p (the share of true)",
    "rate": "boolean takes p (the share of true); missing takes the share of empty cells",
    "share": "boolean takes p (the share of true)",
    "true_rate": "boolean takes p (the share of true)",
    "min": "numeric uniform takes lo and hi; datetime takes start and end; for a bound use a "
           "constraint such as \"x >= 0\"",
    "max": "numeric uniform takes lo and hi; datetime takes start and end; for a bound use a "
           "constraint such as \"x <= 100\"",
    "from": "datetime takes start and end",
    "to": "datetime takes start and end",
    "format": "datetime values are ISO dates or timestamps; there is no format option",
    "unique": "use type 'identifier' for a unique key",
    "nullable": "use missing: the share of empty cells, e.g. 0.05",
    "null_rate": "use missing: the share of empty cells, e.g. 0.05",
    "missing_rate": "use missing: the share of empty cells, e.g. 0.05",
    "distribution": "use dist",
    "precision": "use decimals",
    "round": "use decimals",
    "integer": "use dtype 'Int64' with decimals 0",
    "median": _LOGNORMAL_HINT,
    "average": "normal, poisson and negbinom take mean",
    "expression": "computed columns go in the top-level 'derived': {column: expression}",
    "formula": "computed columns go in the top-level 'derived': {column: expression}",
    "description": "column descriptions are not stored; leave this key out",
}
_TOP_HINTS: dict[str, str] = {
    "rows": "the number of rows is the tool's rows argument, not part of the spec",
    "n_rows": "the number of rows is the tool's rows argument, not part of the spec",
    "n": "the number of rows is the tool's rows argument, not part of the spec",
    "size": "the number of rows is the tool's rows argument, not part of the spec",
    "seed": "the seed is the tool's seed argument",
    "rules": "rules go in 'constraints': a list of expressions such as \"age >= 18\"",
    "checks": "rules go in 'constraints': a list of expressions such as \"age >= 18\"",
    "computed": "computed columns go in 'derived': {column: expression}",
    "formulas": "computed columns go in 'derived': {column: expression}",
    "relationships": ("use 'correlations' for how two columns move together, 'constraints' for "
                      "rules and 'derived' for formulas"),
    "table": "the table name goes in 'name'",
    "fields": "columns go in 'columns': a list of column objects",
    "schema": "columns go in 'columns': a list of column objects",
}

# ---------------------------------------------------------------------------------------------
# the published schema
# ---------------------------------------------------------------------------------------------


def _num(description: str) -> dict[str, Any]:
    return {"type": "number", "description": description}


COLUMN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Column name (unique)."},
        "type": {"type": "string", "enum": list(COLUMN_TYPES)},
        "dist": {
            "type": "string",
            "enum": list(DISTS),
            "description": (
                "numeric only. Parameters: normal(mean, sd); lognormal(mu, sigma, shift?) with "
                "median = shift + e^mu; gamma(shape, scale, loc?) with mean = loc + shape*scale; "
                "beta(a, b, lo?, hi?); uniform(lo, hi); poisson(mean); negbinom(mean, r, shift?) "
                "for spread-out counts. poisson and negbinom give whole numbers."
            ),
        },
        "mean": _num("normal, poisson, negbinom: the mean."),
        "sd": _num("normal: the standard deviation."),
        "mu": _num("lognormal: mean of log(value)."),
        "sigma": _num("lognormal: standard deviation of log(value)."),
        "shape": _num("gamma: shape."),
        "scale": _num("gamma: scale."),
        "loc": _num("gamma: added to every value (default 0)."),
        "a": _num("beta: first shape parameter."),
        "b": _num("beta: second shape parameter."),
        "lo": _num("uniform, beta: lower end."),
        "hi": _num("uniform, beta: upper end."),
        "r": _num("negbinom: dispersion; smaller is more spread out (1 to 10 is typical)."),
        "shift": _num("lognormal, negbinom: added to every value (negbinom: a whole number)."),
        "decimals": {"type": "integer", "minimum": 0, "maximum": 10,
                     "description": "numeric: round values to this many decimals."},
        "dtype": {"type": "string", "enum": list(NUMERIC_DTYPES),
                  "description": "numeric: 'Int64' stores whole numbers."},
        "probs": {"type": "object", "additionalProperties": {"type": "number", "minimum": 0},
                  "description": "categorical: {label: share}; shares sum to 1."},
        "p": {"type": "number", "minimum": 0, "maximum": 1,
              "description": "boolean: share of true."},
        "start": {"type": "string",
                  "description": "datetime: first value, ISO date (2024-01-01) or timestamp."},
        "end": {"type": "string",
                "description": "datetime: last value; values are spread evenly from start to end."},
        "kind": {"type": "string", "enum": list(ID_KINDS),
                 "description": "identifier: int_sequence (1, 2, 3, ...) or uuid4."},
        "start_value": {"type": "integer",
                        "description": "identifier int_sequence: first value (default 1)."},
        "missing": {"type": "number", "minimum": 0, "exclusiveMaximum": 1,
                    "description": "Share of empty cells, e.g. 0.05 (not for identifiers)."},
    },
    "required": ["name", "type"],
    "additionalProperties": False,
}

SPEC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "The table to create. Same format as the engine's `ectype author` spec.",
    "properties": {
        "name": {"type": "string", "description": "Table name (default: the output file's name)."},
        "columns": {"type": "array", "minItems": 1, "items": COLUMN_SCHEMA},
        "derived": {
            "type": "object",
            "additionalProperties": {
                "anyOf": [
                    {"type": "string"},
                    {"type": "object",
                     "properties": {"expression": {"type": "string"},
                                    "dtype": {"type": "string",
                                              "enum": list(DERIVED_DTYPES)}},
                     "required": ["expression"], "additionalProperties": False},
                ],
            },
            "description": (
                "Columns computed on every row: {column: expression}, e.g. "
                "{\"total\": \"round(quantity * price, 2)\"}. May use earlier derived columns. "
                "The type follows the expression (number; true/false for comparisons and "
                "is_null; text or whole numbers from lookup/step; whole numbers from floor, "
                "ceil, round(x), date parts); to set it, give "
                "{\"expression\": \"...\", \"dtype\": \"Int64\"}."
            ),
        },
        "constraints": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Rules every row obeys, e.g. \"age >= 18\" or "
                "\"date_diff_days(ship_date, order_date) >= 1\". Rows that break a rule are "
                "redrawn, which shifts the columns involved; the result reports how much."
            ),
        },
        "correlations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "columns": {"type": "array", "items": {"type": "string"},
                                "minItems": 2, "maxItems": 2},
                    "rho": {"type": "number", "exclusiveMinimum": -1, "exclusiveMaximum": 1},
                    "method": {"type": "string", "enum": list(CORR_METHODS),
                               "description": "spearman (default): rank correlation of the "
                                              "values. latent: strength of the underlying link, "
                                              "for rare booleans and categories."},
                },
                "required": ["columns", "rho"],
                "additionalProperties": False,
            },
            "description": (
                "How pairs of non-identifier, non-derived columns move together. For a "
                "categorical, higher means later in its probs order; for a boolean, true."
            ),
        },
    },
    "required": ["columns"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------------------------
# parsed form
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    type: str
    dist: str | None = None
    params: dict[str, float] = field(default_factory=dict)  # canonical names, defaults filled
    decimals: int | None = None
    dtype: str | None = None
    probs: dict[str, float] = field(default_factory=dict)
    p: float | None = None
    start: str | None = None
    end: str | None = None
    kind: str | None = None
    missing: float = 0.0


@dataclass(frozen=True)
class DerivedSpec:
    column: str
    expression: str
    dtype: str
    logical_type: str


@dataclass(frozen=True)
class CorrelationSpec:
    a: str
    b: str
    rho: float
    method: str


@dataclass(frozen=True)
class ParsedSpec:
    name: str
    columns: tuple[ColumnSpec, ...]
    derived: tuple[DerivedSpec, ...]
    constraints: tuple[str, ...]
    correlations: tuple[CorrelationSpec, ...]
    engine_spec: dict[str, Any]
    notes: tuple[str, ...] = ()

    @property
    def output_columns(self) -> int:
        return len(self.columns) + len(self.derived)


# ---------------------------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------------------------


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "?", "!")) else text + "."


def _fail(where: str, problem: str, hint: str | None = None) -> SpecError:
    text = _sentence(f"Spec error in {where}: {problem}")
    if hint:
        text += " Hint: " + _sentence(hint)
    return SpecError(text)


def _suggest(key: str, options: Sequence[str]) -> str | None:
    close = difflib.get_close_matches(key, list(options), n=1, cutoff=0.75)
    return f"did you mean '{close[0]}'?" if close else None


def _is_number(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(float(x))


def _number(x: Any, where: str, what: str) -> float:
    if not _is_number(x):
        raise _fail(where, f"{what} must be a number, got {json.dumps(x, default=str)}")
    return float(x)


def _share(x: Any, where: str, what: str, *, upper_inclusive: bool) -> float:
    v = _number(x, where, what)
    ok = 0.0 <= v <= 1.0 if upper_inclusive else 0.0 <= v < 1.0
    if not ok:
        hint = f"{v:g}% is {v / 100:g}" if 1.0 < v <= 100.0 else None
        bound = "[0, 1]" if upper_inclusive else "[0, 1)"
        raise _fail(where, f"{what} is a share in {bound}, got {v:g}", hint)
    return v


def _check_iso(value: Any, where: str, what: str) -> tuple[str, bool]:
    if not isinstance(value, str) or not value.strip():
        raise _fail(where, f"{what} must be an ISO date or timestamp string such as "
                           f"\"2024-01-31\", got {json.dumps(value, default=str)}")
    text = value.strip()
    try:
        if len(text) == 10:
            dt.date.fromisoformat(text)
            return text, True
        dt.datetime.fromisoformat(text)
        return text, False
    except ValueError:
        raise _fail(where, f"{what} {text!r} is not an ISO date or timestamp",
                    "write dates as YYYY-MM-DD and timestamps as YYYY-MM-DDTHH:MM:SS") from None


def _unknown_key(where: str, key: str, allowed: Sequence[str], hints: Mapping[str, str]) -> SpecError:
    hint = hints.get(key.lower()) or _suggest(key, allowed)
    return _fail(where, f"unknown key '{key}'; allowed keys are {', '.join(sorted(allowed))}", hint)


def _parse_numeric(where: str, name: str, entry: Mapping[str, Any]) -> ColumnSpec:
    dist = entry.get("dist", "normal")
    if not isinstance(dist, str) or dist not in DISTS:
        hint = _DIST_HINTS.get(str(dist).lower()) or _suggest(str(dist), DISTS)
        raise _fail(where, f"unknown dist {json.dumps(dist, default=str)}; choose one of "
                           f"{', '.join(DISTS)}", hint)
    accepted = _ACCEPTED[dist]
    raw: dict[str, Any] = {}
    nested = entry.get("params")
    if nested is not None:
        if not isinstance(nested, Mapping):
            raise _fail(where, "params must be an object of numbers")
        raw.update(nested)
    inline = {k: v for k, v in entry.items() if k in _PARAM_KEYS}
    both = sorted(set(inline) & set(raw))
    if both:
        raise _fail(where, f"parameter '{both[0]}' is given both inline and under params; give "
                           f"it once")
    raw.update(inline)
    params: dict[str, float] = {}
    for key, value in raw.items():
        if key not in accepted:
            hint = (_LOGNORMAL_HINT if dist == "lognormal" and key in ("mean", "sd", "median")
                    else _GAMMA_HINT if dist == "gamma" and key in ("mean", "sd")
                    else None)
            raise _fail(where, f"{dist} has no parameter '{key}'; it takes {_DOCUMENTED[dist]}",
                        hint)
        canon = accepted[key]
        if canon in params:
            raise _fail(where, f"{dist} parameter '{key}' is given twice (under two spellings)")
        params[canon] = _number(value, where, f"parameter '{key}'")
    for key, value in _DEFAULTS.get(dist, {}).items():
        params.setdefault(key, value)
    missing = [k for k in _CANONICAL[dist] if k not in params]
    if missing:
        documented = {v: k for k, v in reversed(list(accepted.items()))}
        names = ", ".join(documented.get(k, k) for k in missing)
        raise _fail(where, f"{dist} needs {names}; it takes {_DOCUMENTED[dist]}",
                    _LOGNORMAL_HINT if dist == "lognormal" else None)
    decimals = entry.get("decimals")
    if decimals is not None and (not isinstance(decimals, int) or isinstance(decimals, bool)
                                 or not 0 <= decimals <= 10):
        raise _fail(where, f"decimals must be a whole number from 0 to 10, got {decimals!r}")
    dtype = entry.get("dtype")
    if dtype is not None and dtype not in NUMERIC_DTYPES:
        raise _fail(where, f"dtype must be one of {', '.join(NUMERIC_DTYPES)}, got {dtype!r}",
                    "Int64 for whole numbers, Float64 otherwise")
    return ColumnSpec(name=name, type="numeric", dist=dist, params=params, decimals=decimals,
                      dtype=dtype)


def _parse_column(index: int, entry: Any, seen: set[str]) -> ColumnSpec:
    where = f"columns[{index}]"
    if not isinstance(entry, Mapping):
        raise _fail(where, "each column must be an object like "
                           "{\"name\": \"age\", \"type\": \"numeric\", ...}")
    name = entry.get("name")
    if not isinstance(name, str) or not name.strip():
        raise _fail(where, "every column needs a non-empty string 'name'")
    where = f"column '{name}'"
    if name in seen:
        raise _fail(where, "this name is used twice; column names must be unique")
    if name.startswith("__"):
        raise _fail(where, "names starting with '__' are reserved")
    seen.add(name)
    ctype = entry.get("type")
    if ctype not in COLUMN_TYPES:
        hint = _TYPE_HINTS.get(str(ctype).lower()) or _suggest(str(ctype), COLUMN_TYPES)
        if ctype is None:
            raise _fail(where, f"'type' is required; choose one of {', '.join(COLUMN_TYPES)}")
        raise _fail(where, f"unknown type {json.dumps(ctype, default=str)}; choose one of "
                           f"{', '.join(COLUMN_TYPES)}", hint)
    allowed = _COMMON_KEYS | _TYPE_KEYS[ctype]
    for key in entry:
        if key not in allowed:
            if ctype != "numeric" and key in {*_PARAM_KEYS, "dist", "decimals", "dtype"}:
                raise _fail(where, f"'{key}' applies to numeric columns, not {ctype}",
                            _KEY_HINTS.get(key))
            raise _unknown_key(where, key, sorted(allowed), _KEY_HINTS)
    if ctype == "numeric":
        col = _parse_numeric(where, name, entry)
    elif ctype == "categorical":
        probs = entry.get("probs")
        if not isinstance(probs, Mapping) or not probs:
            raise _fail(where, "categorical needs probs: {label: share}, e.g. "
                               "{\"web\": 0.7, \"store\": 0.3}")
        if len(probs) > MAX_LABELS:
            raise _fail(where, f"{len(probs)} labels is more than this server accepts "
                               f"({MAX_LABELS})")
        shares = {str(k): _number(v, where, f"share of label {k!r}") for k, v in probs.items()}
        if any(v < 0 for v in shares.values()):
            raise _fail(where, "shares must be >= 0")
        total = sum(shares.values())
        if abs(total - 1.0) > 0.01:
            hint = ("these look like percentages; divide each by 100" if abs(total - 100) < 1
                    else "give shares that sum to 1")
            raise _fail(where, f"probs sum to {total:g}, not 1", hint)
        col = ColumnSpec(name=name, type="categorical", probs=shares)
    elif ctype == "boolean":
        if "p" not in entry:
            raise _fail(where, "boolean needs p, the share of true (e.g. 0.03 for 3%)")
        col = ColumnSpec(name=name, type="boolean",
                         p=_share(entry["p"], where, "p", upper_inclusive=True))
    elif ctype == "datetime":
        for key in ("start", "end"):
            if key not in entry:
                raise _fail(where, f"datetime needs start and end (ISO dates such as "
                                   f"\"2024-01-01\"); '{key}' is missing")
        start, d0 = _check_iso(entry["start"], where, "start")
        end, d1 = _check_iso(entry["end"], where, "end")
        if d0 != d1:
            raise _fail(where, "start and end must both be dates (YYYY-MM-DD) or both timestamps")
        if not d0 and ((dt.datetime.fromisoformat(start).tzinfo is None)
                       != (dt.datetime.fromisoformat(end).tzinfo is None)):
            raise _fail(where, "start and end must both have a time zone (such as Z or +02:00) "
                               "or both have none")
        if (dt.date.fromisoformat(end) <= dt.date.fromisoformat(start) if d0 else
                dt.datetime.fromisoformat(end) <= dt.datetime.fromisoformat(start)):
            raise _fail(where, "end must be after start")
        col = ColumnSpec(name=name, type="datetime", start=start, end=end)
    else:
        kind = entry.get("kind", "int_sequence")
        if kind not in ID_KINDS:
            hint = ("string_token is not available in specs" if kind == "string_token"
                    else _suggest(str(kind), ID_KINDS))
            raise _fail(where, f"identifier kind must be int_sequence or uuid4, got {kind!r}", hint)
        sv = entry.get("start_value")
        if sv is not None and (not isinstance(sv, int) or isinstance(sv, bool)):
            raise _fail(where, "start_value must be a whole number")
        col = ColumnSpec(name=name, type="identifier", kind=kind)
    if "missing" in entry:
        col = replace(col, missing=_share(entry["missing"], where, "missing",
                                          upper_inclusive=False))
    return col


# --- expression scanning (type inference for derived columns; no evaluation) -----------------


def _tokens(expression: str) -> list[tuple[str, str]]:
    """Coarse tokens: ("str"|"num"|"id"|"op"|"("|")"|","|"kw", text). Never raises."""
    out: list[tuple[str, str]] = []
    i, n = 0, len(expression)
    while i < n:
        c = expression[i]
        if c.isspace():
            i += 1
        elif c in "'\"":
            j = i + 1
            while j < n and expression[j] != c:
                j += 2 if expression[j] == "\\" else 1
            out.append(("str", expression[i:j + 1]))
            i = j + 1
        elif c == "`":
            j = i + 1
            while j < n:
                if expression[j] == "`":
                    if j + 1 < n and expression[j + 1] == "`":
                        j += 2
                        continue
                    break
                j += 1
            out.append(("id", expression[i:j + 1]))
            i = j + 1
        elif c.isdigit() or (c == "." and i + 1 < n and expression[i + 1].isdigit()):
            j = i
            while j < n and (expression[j].isalnum() or expression[j] in "._" or
                             (expression[j] in "+-" and expression[j - 1] in "eE")):
                j += 1
            out.append(("num", expression[i:j]))
            i = j
        elif c.isalpha() or c == "_":
            j = i
            while j < n and (expression[j].isalnum() or expression[j] == "_"):
                j += 1
            word = expression[i:j]
            kind = "kw" if word in ("and", "or", "not", "implies", "in", "true", "false",
                                    "null") else "id"
            out.append((kind, word))
            i = j
        elif c in "(),":
            out.append((c, c))
            i += 1
        else:
            two = expression[i:i + 2]
            if two in ("==", "!=", "<=", ">="):
                out.append(("op", two))
                i += 2
            else:
                out.append(("op", c))
                i += 1
    return out


def _call_args(toks: list[tuple[str, str]]) -> list[list[tuple[str, str]]] | None:
    """For tokens `f ( a , b , ... )` spanning the whole expression, the argument token lists."""
    if len(toks) < 3 or toks[0][0] != "id" or toks[1][0] != "(" or toks[-1][0] != ")":
        return None
    depth = 0
    args: list[list[tuple[str, str]]] = []
    cur: list[tuple[str, str]] = []
    for pos, (kind, text) in enumerate(toks[1:], start=1):
        if kind == "(":
            depth += 1
            if depth == 1:
                continue
        elif kind == ")":
            depth -= 1
            if depth == 0:
                if pos != len(toks) - 1:  # `f(a) / g(b)`: the call is not the whole expression
                    return None
                args.append(cur)
                break
        elif kind == "," and depth == 1:
            args.append(cur)
            cur = []
            continue
        cur.append((kind, text))
    return args if depth == 0 else None


_WHOLE_FUNCTIONS = ("floor", "ceil", "year", "quarter", "month", "week", "day", "weekday",
                    "fiscal_year")


def _is_whole_literal(token: tuple[str, str]) -> bool:
    kind, text = token
    return kind == "num" and text.isdigit()


def mixed_table_values(expression: str) -> bool:
    """True when a top-level lookup()/step() mixes text values with other values.

    The engine accepts it, but the column gets one type, so the values of the other kind come
    out empty without an error."""
    toks = _tokens(expression)
    while len(toks) >= 2 and toks[0][0] == "(" and toks[-1][0] == ")":
        depth, closes = 0, -1
        for pos, (kind, _) in enumerate(toks):
            depth += 1 if kind == "(" else -1 if kind == ")" else 0
            if depth == 0:
                closes = pos
                break
        if closes != len(toks) - 1:
            break
        toks = toks[1:-1]
    args = _call_args(toks)
    if args is None or toks[0][1] not in ("lookup", "step") or len(args) < 3:
        return False
    if toks[0][1] == "lookup":
        pairs = args[1:]
        values = pairs[1::2] + ([pairs[-1]] if len(pairs) % 2 else [])
    else:
        values = args[1::2]
    kinds = {"text" if (len(v) == 1 and v[0][0] == "str") else "other"
             for v in values if v != [("kw", "null")]}
    return kinds == {"text", "other"}


def infer_derived_type(expression: str) -> tuple[str, str]:
    """(dtype, logical type) of a derived column from its expression text.

    - a top-level comparison or logical operator, or is_null()/is_not_null(): Boolean;
    - a top-level lookup()/step() whose values are all text: String; all true/false: Boolean;
      all whole numbers: Int64;
    - a top-level floor(), ceil(), round(x) or round(x, 0), or a calendar part: Int64;
    - anything else: a number (Float64).

    The engine stores a mapping-form derived column as Float64, and text cast to Float64
    becomes empty cells without an error, so this matters.
    """
    toks = _tokens(expression)
    while len(toks) >= 2 and toks[0][0] == "(" and toks[-1][0] == ")":
        # drop parentheses around the whole expression: "(x > 1)", but not "(a) + (b)"
        depth, closes = 0, -1
        for pos, (kind, _) in enumerate(toks):
            depth += 1 if kind == "(" else -1 if kind == ")" else 0
            if depth == 0:
                closes = pos
                break
        if closes != len(toks) - 1:
            break
        toks = toks[1:-1]
    if toks and toks[0] == ("kw", "not"):
        return "Boolean", "boolean"
    depth = 0
    for kind, text in toks:
        if kind == "(":
            depth += 1
        elif kind == ")":
            depth -= 1
        elif depth == 0 and ((kind == "op" and text in ("==", "!=", "<", "<=", ">", ">="))
                             or (kind == "kw" and text in ("and", "or", "not", "implies", "in"))):
            return "Boolean", "boolean"
    args = _call_args(toks)
    if args is None:
        return "Float64", "continuous"
    func = toks[0][1]
    if func in ("is_null", "is_not_null"):
        return "Boolean", "boolean"
    if func in _WHOLE_FUNCTIONS:
        return "Int64", "discrete"
    if func == "round" and (len(args) == 1 or (len(args) == 2 and args[1] == [("num", "0")])):
        return "Int64", "discrete"
    if func in ("lookup", "step") and len(args) >= 3:
        if func == "lookup":
            pairs = args[1:]
            values = pairs[1::2] + ([pairs[-1]] if len(pairs) % 2 else [])
        else:
            values = args[1::2]
        single = [v[0] for v in values if len(v) == 1 and v[0] != ("kw", "null")]
        if len(single) == len([v for v in values if v != [("kw", "null")]]) and single:
            if all(k == "str" for k, _ in single):
                return "String", "categorical"
            if all(k == "kw" and t in ("true", "false") for k, t in single):
                return "Boolean", "boolean"
            if all(_is_whole_literal(t) for t in single):
                return "Int64", "discrete"
    return "Float64", "continuous"


_LOGICAL_FOR_DTYPE = {"Float64": "continuous", "Int64": "discrete", "String": "categorical",
                      "Boolean": "boolean"}


def _parse_derived(raw: Any, names: set[str]) -> list[DerivedSpec]:
    if raw is None:
        return []
    items: list[tuple[str, Any, Any]] = []
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if isinstance(v, Mapping):  # {"total": {"expression": "...", "dtype": "Int64"}}
                extra = set(v) - {"expression", "dtype"}
                if extra or "expression" not in v:
                    raise _fail(f"derived column '{k}'", "write it as an expression string, or "
                                "as {\"expression\": \"...\", \"dtype\": \"Int64\"}")
                items.append((str(k), v["expression"], v.get("dtype")))
            else:
                items.append((str(k), v, None))
    elif isinstance(raw, list):
        for i, d in enumerate(raw):
            if not isinstance(d, Mapping) or "column" not in d or "expression" not in d:
                raise _fail(f"derived[{i}]", "each entry needs 'column' and 'expression' (or "
                                             "write derived as {column: expression})")
            extra = set(d) - {"column", "expression", "dtype", "logical_type"}
            if extra:
                raise _fail(f"derived[{i}]", f"unknown keys {sorted(extra)}")
            items.append((str(d["column"]), d["expression"], d.get("dtype")))
    else:
        raise _fail("derived", "derived must be an object {column: expression}, e.g. "
                               "{\"total\": \"round(quantity * price, 2)\"}")
    out: list[DerivedSpec] = []
    for col, expr, dtype in items:
        where = f"derived column '{col}'"
        if col in names:
            raise _fail(where, "this name is already a column; pick another name for the "
                               "computed column")
        if not isinstance(expr, str) or not expr.strip():
            raise _fail(where, "the expression must be a non-empty string")
        if len(expr) > MAX_EXPRESSION_CHARS:
            raise _fail(where, f"the expression is longer than {MAX_EXPRESSION_CHARS} characters")
        if dtype is None:
            if mixed_table_values(expr):
                raise _fail(where, "the lookup or step values mix text and numbers, so one kind "
                                   "would come out empty", "make them all text (in quotes) or "
                                   "all numbers")
            dtype, logical = infer_derived_type(expr)
        elif dtype in _LOGICAL_FOR_DTYPE:
            logical = _LOGICAL_FOR_DTYPE[dtype]
        else:
            raise _fail(where, f"dtype must be one of {', '.join(DERIVED_DTYPES)}, got {dtype!r}")
        names.add(col)
        out.append(DerivedSpec(column=col, expression=expr.strip(), dtype=dtype,
                               logical_type=logical))
    return out


def _parse_constraints(raw: Any) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise _fail("constraints", "constraints must be a list of expression strings, e.g. "
                                   "[\"age >= 18\"]")
    out: list[str] = []
    for i, c in enumerate(raw):
        expr = c.get("expression") if isinstance(c, Mapping) else c
        if not isinstance(expr, str) or not expr.strip():
            raise _fail(f"constraints[{i}]", "each rule must be a non-empty expression string")
        if len(expr) > MAX_EXPRESSION_CHARS:
            raise _fail(f"constraints[{i}]",
                        f"the rule is longer than {MAX_EXPRESSION_CHARS} characters")
        out.append(expr.strip())
    return out


def _parse_correlations(raw: Any, columns: Mapping[str, ColumnSpec],
                        derived: set[str]) -> list[CorrelationSpec]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise _fail("correlations", "correlations must be a list like "
                                    "[{\"columns\": [\"income\", \"age\"], \"rho\": 0.4}]")
    out: list[CorrelationSpec] = []
    for i, c in enumerate(raw):
        where = f"correlations[{i}]"
        if isinstance(c, Mapping):
            extra = set(c) - {"columns", "rho", "method"}
            if extra:
                raise _unknown_key(where, sorted(extra)[0], ["columns", "rho", "method"],
                                   {"r": "use rho", "value": "use rho", "pair": "use columns"})
            pair, rho, method = c.get("columns"), c.get("rho"), c.get("method", "spearman")
        elif isinstance(c, list) and len(c) in (3, 4):
            pair, rho = c[:2], c[2]
            method = c[3] if len(c) == 4 else "spearman"
        else:
            raise _fail(where, "write each correlation as "
                               "{\"columns\": [\"a\", \"b\"], \"rho\": 0.4}")
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(isinstance(x, str) for x in pair)):
            raise _fail(where, "columns must be a list of two column names")
        a, b = pair
        for x in (a, b):
            if x in derived:
                raise _fail(where, f"'{x}' is a derived column and cannot be correlated",
                            "correlate the columns it is computed from instead")
            if x not in columns:
                raise _fail(where, f"unknown column '{x}'", _suggest(x, list(columns)))
            if columns[x].type == "identifier":
                raise _fail(where, f"'{x}' is an identifier and cannot be correlated")
        if a == b:
            raise _fail(where, "a column cannot be correlated with itself")
        r = _number(rho, where, "rho")
        if not -1.0 < r < 1.0:
            raise _fail(where, f"rho must be strictly between -1 and 1, got {r:g}")
        if method not in CORR_METHODS:
            raise _fail(where, f"method must be spearman or latent, got {method!r}")
        out.append(CorrelationSpec(a=a, b=b, rho=r, method=str(method)))
    return out


def parse_spec(obj: Any, *, limits: Limits, default_name: str) -> ParsedSpec:
    """Validate a spec (an object already decoded from JSON) and convert it for the engine.

    Raises ``SpecError`` with one actionable message for the first problem found.
    """
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except ValueError:
            raise _fail("spec", "the spec must be a JSON object") from None
    if not isinstance(obj, Mapping):
        raise _fail("spec", "the spec must be an object with a 'columns' list")
    size = len(json.dumps(obj, default=str))
    if size > limits.max_spec_bytes:
        raise _fail("spec", f"it is {size:,} characters; this server accepts specs up to "
                            f"{limits.max_spec_bytes:,}")
    for key in obj:
        if key not in _TOP_KEYS:
            raise _unknown_key("spec", str(key), ["name", "columns", "derived", "constraints",
                                                  "correlations"], _TOP_HINTS)
    raw_cols = obj.get("columns")
    if isinstance(raw_cols, Mapping):  # the engine also accepts {name: entry}
        raw_cols = [{"name": k, **v} if isinstance(v, Mapping) else v for k, v in raw_cols.items()]
    if not isinstance(raw_cols, list) or not raw_cols:
        raise _fail("spec", "'columns' must be a non-empty list of column objects")
    if len(raw_cols) > limits.max_spec_columns:
        raise _fail("spec", f"{len(raw_cols)} columns is more than this server accepts "
                            f"({limits.max_spec_columns})")
    seen: set[str] = set()
    columns = [_parse_column(i, e, seen) for i, e in enumerate(raw_cols)]
    by_name = {c.name: c for c in columns}
    missing_map = obj.get("missing")
    if missing_map is not None:
        if not isinstance(missing_map, Mapping):
            raise _fail("missing", "missing must be an object {column: share}")
        for col, rate in missing_map.items():
            if col not in by_name:
                raise _fail("missing", f"unknown column '{col}'")
            if by_name[col].type == "identifier":
                raise _fail("missing", f"identifier '{col}' cannot have empty cells")
            by_name[col] = replace(by_name[col], missing=_share(
                rate, f"missing['{col}']", "missing", upper_inclusive=False))
        columns = [by_name[c.name] for c in columns]
    names = set(by_name)
    derived = _parse_derived(obj.get("derived"), names)
    if len(columns) + len(derived) > limits.max_spec_columns:
        raise _fail("spec", f"{len(columns) + len(derived)} columns in all is more than this "
                            f"server accepts ({limits.max_spec_columns})")
    constraints = _parse_constraints(obj.get("constraints"))
    correlations = _parse_correlations(obj.get("correlations"), by_name,
                                       {d.column for d in derived})
    build = obj.get("build")
    if build is not None:
        if not isinstance(build, Mapping) or set(build) - _BUILD_KEYS:
            raise _fail("build", f"build accepts only {', '.join(sorted(_BUILD_KEYS))}")
        if build.get("policy", "standard") not in ("standard", "strict"):
            raise _fail("build", "policy must be standard or strict")
    name = obj.get("name") or default_name
    if not isinstance(name, str):
        raise _fail("spec", "name must be a string")
    notes: list[str] = []
    for col in columns:
        if (col.type == "numeric" and col.dist == "uniform" and col.decimals == 0
                and float(col.params["lo"]).is_integer() and float(col.params["hi"]).is_integer()):
            lo, hi = int(col.params["lo"]), int(col.params["hi"])
            notes.append(f"'{col.name}': uniform from {lo} to {hi} rounded to whole numbers gives "
                         f"{lo} and {hi} half the weight of the others; use lo {lo - 0.5:g} and "
                         f"hi {hi + 0.5:g} for equal weight.")

    engine_columns: list[dict[str, Any]] = []
    for raw_entry, col in zip(raw_cols, columns, strict=True):
        entry: dict[str, Any] = {"name": col.name, "type": col.type}
        if col.type == "numeric":
            entry["dist"] = col.dist
            entry["params"] = dict(col.params)
            if col.decimals is not None:
                entry["decimals"] = col.decimals
            if col.dtype is not None:
                entry["dtype"] = col.dtype
        elif col.type == "categorical":
            entry["probs"] = dict(col.probs)
        elif col.type == "boolean":
            entry["p"] = col.p
        elif col.type == "datetime":
            entry["start"], entry["end"] = col.start, col.end
        else:
            entry["kind"] = col.kind
            if isinstance(raw_entry, Mapping) and raw_entry.get("start_value") is not None:
                entry["start_value"] = raw_entry["start_value"]
        if col.missing:
            entry["missing"] = col.missing
        engine_columns.append(entry)
    engine_spec: dict[str, Any] = {
        "name": name,
        "columns": engine_columns,
        "derived": [{"column": d.column, "expression": d.expression, "dtype": d.dtype,
                     "logical_type": d.logical_type} for d in derived],
        "constraints": list(constraints),
        "correlations": [{"columns": [c.a, c.b], "rho": c.rho, "method": c.method}
                         for c in correlations],
    }
    if obj.get("description"):
        engine_spec["description"] = str(obj["description"])
    if build:
        engine_spec["build"] = dict(build)
    return ParsedSpec(name=name, columns=tuple(columns), derived=tuple(derived),
                      constraints=tuple(constraints), correlations=tuple(correlations),
                      engine_spec=engine_spec, notes=tuple(notes))


# ---------------------------------------------------------------------------------------------
# requested versus achieved
# ---------------------------------------------------------------------------------------------


class SpecCheck(BaseModel):
    item: str    # column name, "a ~ b" for a correlation
    asked: str
    got: str
    ok: bool
    # True when a rule uses this column: rules redraw rows, so the stated value describes the
    # rows before the rules and a difference is expected (see the suggestion in `got`)
    by_rules: bool = False


def _scalar(x: Any) -> float:
    """A polars scalar as a float (0.0 for None or anything non-numeric)."""
    if isinstance(x, bool) or not isinstance(x, int | float):
        return 0.0
    return float(x)


def _fmt(x: float) -> str:
    if not math.isfinite(x):
        return str(x)
    if abs(x) >= 100:
        return f"{x:.1f}".removesuffix(".0")
    if abs(x) >= 1:
        return f"{x:.2f}".rstrip("0").rstrip(".")
    return f"{x:.3g}"


def _within(got: float, want: float, se: float, floor: float) -> bool:
    return abs(got - want) <= max(4.0 * se, floor)


def _moments(dist: str, p: Mapping[str, float]) -> tuple[float, float]:
    """Mean and sd of each distribution as parameterised by the engine."""
    if dist == "normal":
        return p["mu"], p["sigma"]
    if dist == "lognormal":
        m = p["shift"] + math.exp(p["mu"] + p["sigma"] ** 2 / 2)
        s = math.sqrt((math.exp(p["sigma"] ** 2) - 1) * math.exp(2 * p["mu"] + p["sigma"] ** 2))
        return m, s
    if dist == "gamma":
        return p["loc"] + p["a"] * p["scale"], math.sqrt(p["a"]) * p["scale"]
    if dist == "beta":
        a, b, w = p["a"], p["b"], p["hi"] - p["lo"]
        return p["lo"] + w * a / (a + b), w * math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    if dist == "uniform":
        return (p["lo"] + p["hi"]) / 2, (p["hi"] - p["lo"]) / math.sqrt(12)
    if dist == "poisson":
        return p["lam"], math.sqrt(p["lam"])
    mu, r = p["mu"], p["r"]  # negbinom
    return p["shift"] + mu, math.sqrt(mu + mu * mu / r)


MAX_VALUE_SHARES = 10  # whole-number columns with at most this many values show each share


def _value_shares(vals: pl.Series) -> str | None:
    """'1 0.36, 2 0.28, ...' for a whole-number column with few distinct values, else None."""
    if vals.len() == 0 or vals.n_unique() > MAX_VALUE_SHARES:
        return None
    if not bool((vals == vals.round(0)).all()):
        return None
    counts = sorted((float(k), int(v)) for k, v in vals.value_counts().iter_rows())
    return ", ".join(f"{k:g} {_fmt(v / vals.len())}" for k, v in counts)


def _numeric_check(col: ColumnSpec, s: pl.Series) -> SpecCheck:
    check = _numeric_summary(col, s)
    shares = _value_shares(s.drop_nulls().cast(pl.Float64))
    if shares is not None:
        check = check.model_copy(update={"got": f"{check.got}; shares {shares}"})
    return check


def _numeric_summary(col: ColumnSpec, s: pl.Series) -> SpecCheck:
    assert col.dist is not None
    vals = s.drop_nulls().cast(pl.Float64)
    n = max(vals.len(), 1)
    p = col.params
    mean, sd = _moments(col.dist, p)
    if vals.len() == 0:
        return SpecCheck(item=col.name, asked=f"{col.dist}", got="no values", ok=False)
    got_mean = _scalar(vals.mean())
    got_sd = _scalar(vals.std())
    # Rounding moves each value by at most half a unit, so it can move the mean and the sd by
    # up to that much: allow it (decimals 0 on a skewed rating shifts the mean visibly).
    if col.decimals is not None:
        half_unit = 0.5 * 10.0 ** -col.decimals
    elif col.dtype == "Int64" and col.dist not in ("poisson", "negbinom"):
        half_unit = 0.5
    else:
        half_unit = 0.0
    if col.dist == "lognormal":
        median = p["shift"] + math.exp(p["mu"])
        got_median = _scalar(vals.median())
        se = 1.2533 * p["sigma"] * (median - p["shift"]) / math.sqrt(n)
        floor = max(0.05 * p["sigma"] * max(median - p["shift"], 1e-9), half_unit)
        ok = _within(got_median, median, se, floor)
        return SpecCheck(item=col.name, asked=f"lognormal median {_fmt(median)}",
                         got=f"median {_fmt(got_median)}, mean {_fmt(got_mean)}", ok=ok)
    if col.dist == "uniform":
        lo, hi = p["lo"], p["hi"]
        edge = half_unit or 1e-9
        got_lo, got_hi = _scalar(vals.min()), _scalar(vals.max())
        ok = (got_lo >= lo - edge and got_hi <= hi + edge
              and _within(got_mean, mean, sd / math.sqrt(n), max(0.05 * sd, half_unit)))
        return SpecCheck(item=col.name, asked=f"uniform {_fmt(lo)} to {_fmt(hi)}",
                         got=f"{_fmt(got_lo)} to {_fmt(got_hi)}, mean {_fmt(got_mean)}", ok=ok)
    ok = (_within(got_mean, mean, sd / math.sqrt(n), max(0.05 * sd, half_unit))
          and _within(got_sd, sd, sd / math.sqrt(2 * n), max(0.1 * sd, half_unit)))
    asked = (f"normal mean {_fmt(mean)}, sd {_fmt(sd)}" if col.dist == "normal"
             else f"{col.dist} mean {_fmt(mean)}, sd {_fmt(sd)}")
    if half_unit:
        asked += " before rounding"
    return SpecCheck(item=col.name, asked=asked,
                     got=f"mean {_fmt(got_mean)}, sd {_fmt(got_sd)}", ok=ok)


def _share_ok(got: float, want: float, n: int) -> bool:
    se = math.sqrt(max(want * (1 - want), 1e-12) / max(n, 1))
    return _within(got, want, se, 0.01)


MAX_LABELS_SHOWN = 6


def _categorical_check(col: ColumnSpec, s: pl.Series, *, suggest: bool = False) -> SpecCheck:
    """Stated versus achieved shares, in the order the spec lists the labels (the order
    correlations use). With ``suggest``, an off result also gets shares to state instead."""
    vals = s.drop_nulls().cast(pl.String)
    n = vals.len()
    counts = {str(k): int(v) for k, v in vals.value_counts().iter_rows()}
    shares = {k: counts.get(k, 0) / max(n, 1) for k in col.probs}
    extra = sum(v for k, v in counts.items() if k not in col.probs)
    ok = all(_share_ok(shares[k], col.probs[k], n) for k in col.probs) and extra == 0
    shown = list(col.probs)[:MAX_LABELS_SHOWN]
    more = (f" (+{len(col.probs) - MAX_LABELS_SHOWN} more)"
            if len(col.probs) > MAX_LABELS_SHOWN else "")
    asked = ", ".join(f"{k} {_fmt(col.probs[k])}" for k in shown) + more
    got = ", ".join(f"{k} {_fmt(shares[k])}" for k in shown) + more
    if suggest and not ok and all(shares[k] > 0 for k in col.probs):
        # rejection multiplies each label's odds by its own acceptance: divide it back out
        raw = {k: col.probs[k] * col.probs[k] / shares[k] for k in col.probs}
        total = sum(raw.values())
        better = {k: v / total for k, v in raw.items()}
        got += (" (to land at the stated shares after the rules, try "
                + ", ".join(f"{k} {_fmt(better[k])}" for k in shown) + more + ")")
    return SpecCheck(item=col.name, asked=asked, got=got, ok=ok)


def _days(value: str, is_date: bool) -> float:
    if is_date:
        return float((dt.date.fromisoformat(value) - dt.date(1970, 1, 1)).days)
    t = dt.datetime.fromisoformat(value)
    if t.tzinfo is not None:
        t = t.astimezone(dt.UTC).replace(tzinfo=None)
    return (t - dt.datetime(1970, 1, 1)).total_seconds() / 86400.0


def _datetime_check(col: ColumnSpec, s: pl.Series) -> SpecCheck:
    assert col.start is not None and col.end is not None
    is_date = len(col.start) == 10
    vals = s.drop_nulls()
    if vals.len() == 0:
        return SpecCheck(item=col.name, asked=f"{col.start} to {col.end}", got="no values",
                         ok=False)
    if vals.dtype == pl.Date:
        days = vals.cast(pl.Int64).cast(pl.Float64)
    else:
        days = vals.cast(pl.Datetime("us")).cast(pl.Int64).cast(pl.Float64) / 86_400_000_000
    lo, hi = _days(col.start, is_date), _days(col.end, is_date)
    got_lo, got_hi = _scalar(days.min()), _scalar(days.max())
    got_mid = _scalar(days.median())
    width = hi - lo
    ok = (got_lo >= lo - 1 and got_hi <= hi + 1
          and _within(got_mid, (lo + hi) / 2, 0.36 * width / math.sqrt(vals.len()), 0.05 * width))

    def show(d: float) -> str:
        day = dt.date(1970, 1, 1) + dt.timedelta(days=math.floor(d))
        return day.isoformat()

    return SpecCheck(item=col.name, asked=f"spread evenly {col.start} to {col.end}",
                     got=f"{show(got_lo)} to {show(got_hi)}, median {show(got_mid)}", ok=ok)


def _missing_check(col: ColumnSpec, s: pl.Series) -> SpecCheck | None:
    n = s.len()
    got = s.null_count() / max(n, 1)
    if col.missing == 0 and got == 0:
        return None
    return SpecCheck(item=f"{col.name} (empty cells)", asked=_fmt(col.missing), got=_fmt(got),
                     ok=_share_ok(got, col.missing, n))


def _ranks(s: pl.Series, col: ColumnSpec) -> pl.Series:
    if col.type == "categorical":
        order = {k: float(i) for i, k in enumerate(col.probs)}
        s = s.cast(pl.String).replace_strict(order, default=None, return_dtype=pl.Float64)
    elif col.type == "boolean":
        s = s.cast(pl.Float64)
    elif col.type == "datetime":
        s = s.cast(pl.Int64).cast(pl.Float64)
    else:
        s = s.cast(pl.Float64)
    return s.rank("average")


def _show_value(x: float, col: ColumnSpec) -> str:
    if col.type == "datetime":
        return (dt.date(1970, 1, 1) + dt.timedelta(days=math.floor(x))).isoformat()
    return _fmt(x)


def _as_number(s: pl.Series, col: ColumnSpec) -> pl.Series:
    if col.type == "datetime":
        if s.dtype == pl.Date:
            return s.cast(pl.Int64).cast(pl.Float64)
        return s.cast(pl.Datetime("us")).cast(pl.Int64).cast(pl.Float64) / 86_400_000_000
    return s.cast(pl.Float64)


def _group_effect(group: ColumnSpec, other: ColumnSpec, df: pl.DataFrame,
                  ) -> tuple[str, float] | None:
    """How `other` differs across the levels of a boolean or categorical `group`.

    Returns a readable text (medians of a number, or shares of a flag, per level) and the
    direction (positive when `other` is higher for later levels / for true)."""
    levels: list[Any] = ([True, False] if group.type == "boolean"
                         else list(group.probs)[:4])
    if not levels or other.type == "categorical":  # labels have no median
        return None
    data = df.select(pl.col(group.name).alias("g"), pl.col(other.name).alias("o")).drop_nulls()
    if group.type == "categorical":
        data = data.with_columns(pl.col("g").cast(pl.String))
    flag = other.type == "boolean"
    parts: list[str] = []
    values: list[float] = []
    for level in levels:
        sub = data.filter(pl.col("g") == level)["o"]
        if sub.len() == 0:
            continue
        v = (_scalar(sub.cast(pl.Float64).mean()) if flag
             else _scalar(_as_number(sub, other).median()))
        values.append(v)
        name = str(level).lower() if group.type == "boolean" else str(level)
        parts.append(f"{name} {_fmt(v) if flag else _show_value(v, other)} (n={sub.len()})")
    if len(values) < 2:
        return None
    what = f"share of {other.name} true" if flag else f"median {other.name}"
    # booleans list True first: higher for true means values[0] > values[1]
    direction = values[0] - values[1] if group.type == "boolean" else values[-1] - values[0]
    return f"{what} by {group.name}: " + ", ".join(parts), direction


def _correlation_check(c: CorrelationSpec, df: pl.DataFrame,
                       cols: Mapping[str, ColumnSpec]) -> SpecCheck:
    a, b = cols[c.a], cols[c.b]
    want = c.rho if c.method == "spearman" else 6 / math.pi * math.asin(c.rho / 2)
    asked = (f"rank correlation {_fmt(c.rho)}" if c.method == "spearman"
             else f"latent correlation {_fmt(c.rho)}")
    discrete = [x for x in (a, b) if x.type in ("boolean", "categorical")]
    if discrete:
        # Ties cap the rank correlation a flag or a category can reach, so the readable claim
        # is the direction: show the other column per level and check that it moves the way
        # the sign of rho says.
        group = a if a.type in ("boolean", "categorical") else b
        other = b if group is a else a
        if group.type == "boolean" and other.type == "categorical":
            group, other = other, group  # show the flag's share per label
        effect = _group_effect(group, other, df)
        if effect is not None:
            text, direction = effect
            ok = direction != 0 and (direction > 0) == (c.rho > 0)
            sense = "higher" if c.rho > 0 else "lower"
            when = (f"when {group.name} is true" if group.type == "boolean"
                    else f"for later labels of {group.name}")
            return SpecCheck(item=f"{c.a} ~ {c.b}",
                             asked=f"{asked}: {other.name} {sense} {when}",
                             got=text, ok=ok)
    pair = pl.DataFrame({"a": _ranks(df[c.a], a), "b": _ranks(df[c.b], b)}).drop_nulls()
    got = _scalar(pair.select(pl.corr("a", "b")).item()) if pair.height > 2 else 0.0
    if discrete:
        ok = (got > 0) == (want > 0) and abs(got) >= 0.02
    else:
        ok = abs(got - want) <= 0.1
    if c.method == "latent":
        asked += f" (about {_fmt(want)} by rank)"
    return SpecCheck(item=f"{c.a} ~ {c.b}", asked=asked, got=f"rank correlation {_fmt(got)}",
                     ok=ok)


def rule_columns(parsed: ParsedSpec) -> set[str]:
    """Spec columns a rule uses, directly or through the derived columns it names."""
    names = {c.name for c in parsed.columns} | {d.column for d in parsed.derived}
    derived = {d.column: d.expression for d in parsed.derived}

    def referenced(expression: str) -> set[str]:
        out: set[str] = set()
        for kind, text in _tokens(expression):
            if kind == "id":
                name = text[1:-1].replace("``", "`") if text.startswith("`") else text
                if name in names:
                    out.add(name)
        return out

    found: set[str] = set()
    todo = [n for rule in parsed.constraints for n in referenced(rule)]
    while todo:
        name = todo.pop()
        if name in found:
            continue
        found.add(name)
        if name in derived:
            todo.extend(referenced(derived[name]))
    return found - set(derived)


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def _compensated(stated: float, achieved: float) -> float | None:
    """The stated share that should land at `stated` after the rules.

    A rule that removes a fixed fraction of the rows with a property multiplies that
    property's odds by a constant, so one step on the log-odds scale is a good estimate."""
    if not (0 < stated < 1 and 0 < achieved < 1):
        return None
    z = _logit(stated) + _logit(stated) - _logit(achieved)
    return min(max(1 / (1 + math.exp(-z)), 0.001), 0.999)


def _with_rules(check: SpecCheck, col: ColumnSpec) -> SpecCheck:
    """Mark a check on a column a rule uses; for an off share, suggest a compensated value."""
    update: dict[str, Any] = {"by_rules": True}
    if not check.ok:
        try:
            got = float(check.got.split()[0])
        except (ValueError, IndexError):
            got = math.nan
        if check.item.endswith("(empty cells)"):
            better = _compensated(col.missing, got)
            if better is not None:
                update["got"] = (f"{check.got} (to land at {_fmt(col.missing)} after the "
                                 f"rules, try missing {_fmt(better)})")
        elif col.type == "boolean" and col.p is not None:
            better = _compensated(col.p, got)
            if better is not None:
                update["got"] = (f"{check.got} (to land at {_fmt(col.p)} after the rules, "
                                 f"try p {_fmt(better)})")
    return check.model_copy(update=update)


def spec_checks(parsed: ParsedSpec, df: pl.DataFrame, *, limit: int = 40) -> tuple[
        list[SpecCheck], int, list[str]]:
    """Requested versus achieved for each spec column, empty-cell rate, correlation and
    derived column, measured on generated rows. Returns (checks, omitted, notes).

    Checks on a column that a rule uses carry ``by_rules=True``: rules redraw rows, so the
    stated values describe the rows before the rules and a shift is expected."""
    checks: list[SpecCheck] = []
    cols = {c.name: c for c in parsed.columns}
    ruled = rule_columns(parsed)
    for col in parsed.columns:
        if col.name not in df.columns:
            checks.append(SpecCheck(item=col.name, asked="present", got="missing", ok=False))
            continue
        s = df[col.name]
        found: list[SpecCheck] = []
        if col.type == "identifier":
            uniq = s.n_unique()
            found.append(SpecCheck(item=col.name, asked=f"unique {col.kind}",
                                   got=f"{uniq} unique of {s.len()}", ok=uniq == s.len()))
        elif col.type == "numeric":
            found.append(_numeric_check(col, s))
        elif col.type == "categorical":
            found.append(_categorical_check(col, s, suggest=col.name in ruled))
        elif col.type == "boolean":
            assert col.p is not None
            vals = s.drop_nulls()
            got = _scalar(vals.cast(pl.Float64).mean()) if vals.len() else 0.0
            found.append(SpecCheck(item=col.name, asked=f"share true {_fmt(col.p)}",
                                   got=_fmt(got), ok=_share_ok(got, col.p, vals.len())))
        else:
            found.append(_datetime_check(col, s))
        if col.type != "identifier":
            m = _missing_check(col, s)
            if m is not None:
                found.append(m)
        if col.name in ruled:
            found = [_with_rules(c, col) for c in found]
        checks += found
    for c in parsed.correlations:
        if c.a in df.columns and c.b in df.columns:
            check = _correlation_check(c, df, cols)
            if c.a in ruled or c.b in ruled:
                check = check.model_copy(update={"by_rules": True})
            checks.append(check)
    notes: list[str] = []
    for d in parsed.derived:
        if d.column in df.columns and df.height and df[d.column].null_count() == df.height:
            checks.append(SpecCheck(item=d.column, asked=f"computed: {d.expression}",
                                    got="empty in every row", ok=False))
            notes.append(f"Derived column '{d.column}' is empty in every row: check that its "
                         f"inputs exist and that the expression gives a value for them.")
    if any(c.by_rules and not c.ok for c in checks):
        notes.append("Checks marked by_rules compare with values you stated for columns that "
                     "rules use; rules redraw rows, so those values describe the rows before "
                     "the rules. Where such a check says 'try ...', state that value instead to "
                     "land at the value you stated.")
    # failed checks first (those not explained by rules before those that are)
    ordered = ([c for c in checks if not c.ok and not c.by_rules]
               + [c for c in checks if not c.ok and c.by_rules] + [c for c in checks if c.ok])
    kept = ordered[:limit]
    return kept, len(checks) - len(kept), notes


SpecStatus = Literal["matches", "differs", "rules_shifted"]


def spec_status(checks: Sequence[SpecCheck]) -> SpecStatus:
    """matches: every check passes; differs: a check that no rule explains is off;
    rules_shifted: only checks on columns that rules use are off (see ``by_rules``)."""
    if any(not c.ok and not c.by_rules for c in checks):
        return "differs"
    if any(not c.ok for c in checks):
        return "rules_shifted"
    return "matches"
