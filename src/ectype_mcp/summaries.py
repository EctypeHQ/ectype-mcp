"""Safe, small, structured summaries of fingerprints, validation reports and drift reports.

Privacy rule: for a FITTED fingerprint (made from a real table) nothing here may contain a cell
value of that table. Summaries carry counts, column names, dtypes, logical types, roles,
constraint and target ids, expressions with their literals masked, scores and verdicts. They
never carry category labels, quantiles, means, bounds, lookup tables, weekly profile numbers,
column notes or anything from ``diagnostics``. For an AUTHORED fingerprint (no real data)
expressions and the spec are shown as stored.

No ``ectype`` import here: engine objects are reached through :mod:`ectype_mcp.engine`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel

from ectype_mcp import engine
from ectype_mcp.engine import DriftReport, Fingerprint, ValidationReport

__all__ = [
    "ColumnInfo",
    "DriftSummary",
    "FingerprintInfo",
    "TableDescription",
    "ValidationSummary",
    "describe",
    "inspect",
    "mask_literals",
    "summarize_drift",
    "summarize_validation",
]

MASK = "<value>"

MAX_COLUMNS = 60
MAX_RELATIONSHIPS = 30
MAX_SUGGESTED = 20
MAX_WARNINGS = 10
MAX_RULES = 30
MAX_SPEC_CHARS = 6000
MAX_REASONS = 5
MAX_REASON_CHARS = 300
MAX_TOP = 5
MAX_SCHEMA_CHANGES = 20


# ---------------------------------------------------------------------------------------------
# Models (the tools' output schemas; keep field names)
# ---------------------------------------------------------------------------------------------


class ColumnInfo(BaseModel):
    name: str
    dtype: str
    type: str
    role: str
    nulls: float
    distinct: int | None


class TableDescription(BaseModel):
    rows: int
    column_count: int
    columns: list[ColumnInfo]
    columns_omitted: int
    personal_columns: list[str]
    identifier_columns: list[str]
    reference_columns: list[str]
    excluded_columns: list[str]
    relationships: list[str]
    suggested_rules: list[str]
    warnings: list[str]


class FingerprintInfo(BaseModel):
    name: str
    origin: Literal["authored", "fitted"]
    fingerprint_hash: str
    policy: str
    joint_model: str
    engine_version: str
    format_version: str
    targets: str
    rules: list[str]
    table: TableDescription
    spec: dict[str, Any] | None
    spec_note: str | None


class ValidationSummary(BaseModel):
    passed: bool
    rows: int
    structure: str
    rules: str
    sealed: str
    calibration: str
    holdout: str | None
    failure_reasons: list[str]
    worst_targets: list[str]
    notes: list[str]


class DriftSummary(BaseModel):
    verdict: Literal["no_drift", "drift", "inconclusive"]
    targets_drifted: int
    targets_compared: int
    top_columns: list[str]
    top_pairs: list[str]
    schema_changes: list[str]
    warnings: list[str]


# ---------------------------------------------------------------------------------------------
# Literal masking
# ---------------------------------------------------------------------------------------------

_WORD_OPERATORS = frozenset({"and", "or", "not", "in", "implies"})


def _number_end(text: str, i: int) -> int:
    """End of the numeric literal starting at ``i`` (digits, fraction, exponent)."""
    n = len(text)
    while i < n and text[i].isdigit():
        i += 1
    if i < n and text[i] == ".":
        i += 1
        while i < n and text[i].isdigit():
            i += 1
    if i < n and text[i] in "eE":
        j = i + 1
        if j < n and text[j] in "+-":
            j += 1
        if j < n and text[j].isdigit():
            i = j
            while i < n and text[i].isdigit():
                i += 1
    # a malformed tail such as "1x" belongs to the literal, never to a name
    while i < n and (text[i].isalnum() or text[i] in "._"):
        i += 1
    return i


def mask_literals(expression: str) -> str:
    """Replace every numeric and quoted string literal with ``<value>``.

    Column names stay intact, including names with digits (``col_17``) and backquoted names
    (```weird name 2```, with ``````  escaping a backquote). A minus sign that is a unary sign
    of a number is masked with it (``x > -5`` -> ``x > <value>``). An unterminated string masks
    the rest of the text.
    """
    out: list[str] = []
    i, n = 0, len(expression)
    # the previous significant token: None at the start, "op" after an operator / ( , [,
    # "value" after a name, literal or closing bracket
    prev: str | None = None
    while i < n:
        c = expression[i]
        if c.isspace():
            out.append(c)
            i += 1
            continue
        if c == "`":
            j = i + 1
            while j < n:
                if expression[j] == "`":
                    if j + 1 < n and expression[j + 1] == "`":
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            else:
                j = n
            out.append(expression[i:j])
            i, prev = j, "value"
            continue
        if c in "'\"":
            j = i + 1
            while j < n and expression[j] != c:
                j += 2 if expression[j] == "\\" else 1
            i = min(j + 1, n)
            out.append(MASK)
            prev = "value"
            continue
        if c.isdigit() or (c == "." and i + 1 < n and expression[i + 1].isdigit()):
            i = _number_end(expression, i)
            out.append(MASK)
            prev = "value"
            continue
        if c in "+-" and prev in (None, "op"):
            j = i + 1
            while j < n and expression[j].isspace():
                j += 1
            if j < n and (expression[j].isdigit()
                          or (expression[j] == "." and j + 1 < n and expression[j + 1].isdigit())):
                i = _number_end(expression, j)
                out.append(MASK)
                prev = "value"
                continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (expression[j].isalnum() or expression[j] == "_"):
                j += 1
            word = expression[i:j]
            out.append(word)
            i = j
            prev = "op" if word.lower() in _WORD_OPERATORS else "value"
            continue
        out.append(c)
        i += 1
        prev = "value" if c in ")]" else "op"
    return "".join(out)


# ---------------------------------------------------------------------------------------------
# Fingerprint descriptions
# ---------------------------------------------------------------------------------------------


def _cap(items: Iterable[str], limit: int) -> list[str]:
    out: list[str] = []
    for item in items:
        if len(out) >= limit:
            break
        out.append(item)
    return out


def _one_line(text: str, limit: int = MAX_REASON_CHARS) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _enum(value: Any) -> str:
    return str(getattr(value, "value", value))


def _relationships(fp: Fingerprint, mask: bool) -> list[str]:
    model = fp.manifest.model
    show = mask_literals if mask else (lambda s: s)
    out: list[str] = []
    for t in model.transforms:
        if t.kind == "difference" and t.inputs:
            base = t.inputs[0]
            sign = int(t.params.get("sign", 1) or 1)
            strict = bool(t.params.get("strict"))
            rel = (">" if strict else ">=") if sign > 0 else ("<" if strict else "<=")
            op = "+" if sign > 0 else "-"
            text = f"{t.target} {rel} {base} ({t.target} = {base} {op} gap)"
            if t.params.get("signed"):
                text = (f"{t.target} {rel} {base} on most rows ({t.target} = {base} {op} gap; "
                        f"the gap may be negative)")
            out.append(text)
        elif t.kind == "identity" and len(t.inputs) >= 2:
            op = str(t.params.get("op", "?"))
            out.append(f"{t.target} = {t.inputs[0]} {op} {t.inputs[1]}")
        else:
            out.append(f"{t.target} computed from {', '.join(t.inputs)} ({t.kind})")
    for o in model.orderings:
        bounds = [f">= {c}" for c in o.lower] + [f"<= {c}" for c in o.upper]
        out.append(f"{o.target} {' and '.join(bounds)} (enforced by redraw)")
    for d in model.derived:
        out.append(f"{d.column} = {show(d.expression)}")
    for s in model.sums:
        signs = list(s.signs) or [1] * len(s.parts)
        terms = ""
        for sign, part in zip(signs, s.parts):
            terms += (" - " if sign < 0 else (" + " if terms else "")) + part
        if s.total is not None:
            left = s.total
        else:
            left = MASK if mask else f"{float(s.constant or 0.0):g}"
        out.append(f"{left} = {terms}")
    for c in model.calendars:
        tied = f" (tied to {', '.join(c.anchors)})" if c.anchors else ""
        out.append(f"{c.column}: weekly pattern of dates{tied}")
    for e in model.entities:
        members = [a.column for a in e.attributes]
        if e.anchor is not None:
            members.append(e.anchor.column)
        out.append(f"{e.key} -> {', '.join(members) or '(no attribute)'} (one value per key)")
    return out


def _suggested(fp: Fingerprint, mask: bool) -> list[str]:
    out: list[str] = []
    for s in fp.suggested_constraints:
        family, conf = str(s.family), str(s.confidence_label)
        expression = str(s.expression).strip()
        if expression == "true":
            desc = s.evidence.get("description") if isinstance(s.evidence, dict) else None
            if not isinstance(desc, str) or not desc:
                continue
            text = mask_literals(desc) if mask else desc
        else:
            text = mask_literals(expression) if mask else expression
        out.append(f"{text} ({family}, {conf})")
    return out


def describe(fp: Fingerprint, *, mask: bool) -> TableDescription:
    """Describe the table a fingerprint models. ``mask=True`` masks every literal."""
    m = fp.manifest
    cols = list(m.columns)
    infos = [
        ColumnInfo(
            name=c.name,
            dtype=str(c.physical_dtype),
            type=_enum(c.logical_type),
            role=_enum(c.role),
            nulls=round(float(c.null_fraction or 0.0), 4),
            distinct=int(c.n_unique) if c.n_unique is not None else None,
        )
        for c in cols
    ]
    # a derived column that is new to the source has no column schema in the manifest
    known = {c.name for c in cols}
    infos += [
        ColumnInfo(name=d.column, dtype="unknown", type="unknown", role="derived", nulls=0.0,
                   distinct=None)
        for d in m.model.derived if d.column not in known
    ]

    def by_role(role: str) -> list[str]:
        return [c.name for c in cols if _enum(c.role) == role]

    # Personal-looking columns: pseudonymised ones, and any the engine noted as looking personal
    # whatever it did with them (a unique e-mail column becomes an identifier, free-text names
    # are excluded). Only the fact is used; the note's text is never returned.
    personal = [c.name for c in cols if _enum(c.role) == "pseudonym"
                or any(str(note).startswith("looks like personal data") for note in c.notes)]

    warnings = [_one_line(w) for w in m.disclosure_diagnostics.warnings]
    for col, count in sorted(m.disclosure_diagnostics.pooled_categories.items()):
        warnings.append(f"{col}: {int(count)} rare categories pooled")
    return TableDescription(
        rows=int(m.dataset.source_records),
        column_count=engine.column_count(fp),
        columns=infos[:MAX_COLUMNS],
        columns_omitted=max(0, len(infos) - MAX_COLUMNS),
        personal_columns=personal,
        identifier_columns=by_role("identifier"),
        reference_columns=by_role("reference"),
        excluded_columns=by_role("excluded"),
        relationships=_cap(_relationships(fp, mask), MAX_RELATIONSHIPS),
        suggested_rules=_cap(_suggested(fp, mask), MAX_SUGGESTED),
        warnings=_cap(warnings, MAX_WARNINGS),
    )


def inspect(fp: Fingerprint) -> FingerprintInfo:
    """Describe a fingerprint; literals are masked when it was fitted to real data."""
    m = fp.manifest
    kind = engine.origin(fp)
    mask = kind == "fitted"
    rules = [f"{c.id}: {mask_literals(c.expression) if mask else c.expression}"
             for c in m.constraints.confirmed]
    spec: dict[str, Any] | None = None
    note: str | None = None
    if kind == "authored":
        stored = engine.authored_spec(fp)
        if stored is None:
            note = "the fingerprint does not carry its spec"
        else:
            size = len(json.dumps(stored, separators=(",", ":"), default=str))
            if size > MAX_SPEC_CHARS:
                note = (f"the stored spec is {size:,} characters of compact JSON, over the "
                        f"{MAX_SPEC_CHARS:,} shown here; the columns and rules above describe it")
            else:
                spec = stored
    joint = m.model.joint.kind if m.model.joint is not None else "none"
    table = describe(fp, mask=mask)
    if kind == "authored":
        table.warnings = _cap(["made from a spec: rows is the size of the reference sample "
                               "its targets were measured on, not a source table",
                               *table.warnings], MAX_WARNINGS)
    return FingerprintInfo(
        name=m.dataset.name,
        origin=kind,
        fingerprint_hash=fp.content_hash()[:12],
        policy=str(m.disclosure_policy.profile),
        joint_model=str(joint),
        engine_version=str(m.provenance.engine_version),
        format_version=str(m.fingerprint_version),
        targets=f"{m.targets.n_calibration} calibration + {m.targets.n_sealed} sealed",
        rules=_cap(rules, MAX_RULES),
        table=table,
        spec=spec,
        spec_note=note,
    )


# ---------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------

_SUM_TEXT = re.compile(r"\(([^()]*=[^()]*)\) holds on")
# notes the engine attaches to every report; they explain the method, not this result
_BOILERPLATE_NOTES = ("Withheld from calibration", "Optimizer evidence only")


def _structural_reason(name: str, message: str) -> str:
    if name == "sums":
        # the worst sum is quoted as "(total = a + b)"; a sum of a constant shows the constant
        message = _SUM_TEXT.sub(lambda m: f"({mask_literals(m.group(1))}) holds on", message)
    return f"structural: {name}: {message}"


def summarize_validation(report: ValidationReport) -> ValidationSummary:
    """Counts per section, up to five reasons and worst target ids. No values."""
    structural = list(report.structural)
    failed_checks = [c.name for c in structural if not c.passed]
    structure = f"{len(structural) - len(failed_checks)}/{len(structural)} checks ok"
    if failed_checks:
        structure += ": " + ", ".join(failed_checks)

    hard = [c for c in report.constraints if str(c.severity) == "hard"]
    hard_ok = sum(1 for c in hard if c.passed)
    if hard_ok == len(hard):
        rules = f"{hard_ok}/{len(hard)} hard rules hold on every row"
    else:
        broken = [c.id for c in hard if not c.passed]
        rules = (f"{hard_ok}/{len(hard)} hard rules hold on every row; broken: "
                 + ", ".join(broken[:5]) + (" ..." if len(broken) > 5 else ""))

    sealed = report.sealed
    beyond = len(report.sealed_failures)
    sealed_text = (f"{sealed.n_passed}/{sealed.n} targets passed; {beyond} failed beyond "
                   f"sampling noise")
    calib = report.calibration
    calibration = f"{calib.n_passed}/{calib.n} targets passed (optimizer evidence only)"
    holdout = None
    if report.holdout is not None:
        h = report.holdout
        holdout = f"{h.n_passed}/{h.n} targets passed on real holdout rows"

    reasons = [_structural_reason(c.name, c.message) for c in structural if not c.passed]
    for c in report.hard_violations:
        reasons.append(f"hard rule {c.id} violated by {c.violations} rows"
                       + (" (it could not be evaluated)" if c.error else ""))
    if beyond:
        ids = [r.id for r in report.sealed_failures]
        reasons.append(f"{beyond} of {sealed.n} sealed targets failed beyond sampling noise: "
                       + ", ".join(ids[:5]) + (" ..." if len(ids) > 5 else ""))

    worst: list[tuple[float, str]] = []
    for label, section in (("sealed", sealed), ("calibration", calib),
                           ("holdout", report.holdout)):
        if section is None:
            continue
        for r in section.results:
            if r.passed:
                continue
            ratio = float(r.ratio)
            shown = "inf" if ratio != ratio or ratio == float("inf") else f"{ratio:.2f}"
            key = float("inf") if shown == "inf" else ratio
            # sealed first: it is the evidence
            worst.append((key + (1e9 if label == "sealed" else 0.0),
                          f"{r.id} d/tol={shown} ({label})"))
    worst.sort(key=lambda t: -t[0])

    notes: list[str] = []
    for section in (sealed, report.holdout):
        if section is not None:
            notes += [_one_line(x) for x in section.notes
                      if not str(x).startswith(_BOILERPLATE_NOTES)]
    return ValidationSummary(
        passed=bool(report.passed),
        rows=int(report.header.get("n_rows", 0) or 0),
        structure=structure,
        rules=rules,
        sealed=sealed_text,
        calibration=calibration,
        holdout=holdout,
        failure_reasons=[_one_line(r) for r in reasons[:MAX_REASONS]],
        worst_targets=[w for _, w in worst[:MAX_TOP]],
        notes=_cap(dict.fromkeys(notes), MAX_REASONS),
    )


# ---------------------------------------------------------------------------------------------
# Drift
# ---------------------------------------------------------------------------------------------


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _schema_changes(schema: dict[str, Any]) -> list[str]:
    out = [f"added column {c}" for c in schema.get("added", [])]
    out += [f"removed column {c}" for c in schema.get("removed", [])]
    for col, ch in sorted(dict(schema.get("type_changes", {})).items()):
        out.append(f"type of {col}: {ch.get('a')} -> {ch.get('b')}")
    for col, ch in sorted(dict(schema.get("role_changes", {})).items()):
        out.append(f"role of {col}: {ch.get('a')} -> {ch.get('b')}")
    for col, ch in sorted(dict(schema.get("category_changes", {})).items()):
        out.append(f"category set of {col} changed: {len(ch.get('added', []))} added, "
                   f"{len(ch.get('removed', []))} removed")
    return out


def summarize_drift(report: DriftReport) -> DriftSummary:
    """Verdict, counts, top columns and pairs, schema changes (category changes as counts)."""
    drifted = len(report.drifted_targets)
    if report.drifted:
        verdict: Literal["no_drift", "drift", "inconclusive"] = "drift"
    elif report.inconclusive:
        verdict = "inconclusive"
    else:
        verdict = "no_drift"
    top_columns = []
    for row in report.column_ranking()[:MAX_TOP]:
        text = f"{row['column']} score={float(row['score']):.3g} " \
               f"({_plural(int(row['n_drifted']), 'target')})"
        if row.get("schema"):
            text += f" [schema: {', '.join(row['schema'])}]"
        top_columns.append(text)
    top_pairs = [
        f"{' x '.join(row['columns'])} score={float(row['score']):.3g} "
        f"({_plural(int(row['n_drifted']), 'target')})"
        for row in report.pair_ranking()[:MAX_TOP]
    ]
    warnings = []
    if report.errors:  # first: it is why a verdict is inconclusive
        warnings.append(f"{len(report.errors)} matched target(s) could not be compared")
    warnings += [_one_line(w) for w in report.policy_warnings]
    warnings += [_one_line(x) for x in report.schema.get("notes", [])]
    return DriftSummary(
        verdict=verdict,
        targets_drifted=drifted,
        targets_compared=len(report.targets),
        top_columns=top_columns,
        top_pairs=top_pairs,
        schema_changes=_cap(_schema_changes(dict(report.schema)), MAX_SCHEMA_CHANGES),
        warnings=_cap(warnings, MAX_WARNINGS),
    )
