# ectype-mcp design

Status: decided for 0.1.0 (2026-11-26). Short by intent; the code and tests are the detail.

## Purpose

An agent that needs a table usually invents one: it reasons about distributions, writes NumPy,
runs it, and checks nothing. `ectype-mcp` replaces that with one tool call that writes a
realistic table to disk, keeps every stated rule on every row, reports what it achieved, and
gives the same file for the same seed. Everything runs locally on the Ectype engine
(`ectype-data`). The from-nothing path (a short spec, no data) is the centre; the real-data path
(profile a table, generate look-alike rows) uses the same tools.

## Versions

| Thing | Version | Why |
| --- | --- | --- |
| MCP specification | 2026-07-28 (current), and every earlier revision back to 2024-11-05 | The SDK negotiates: `server/discover` for 2026-07-28 clients, the `initialize` handshake for older ones. Both are tested over stdio. |
| MCP Python SDK | `mcp>=2.3,<3` (built against 2.3.0, 2026-10-02) | Current stable line; implements 2026-07-28; `MCPServer` (formerly FastMCP) gives tool schemas from type hints, structured output, `ToolError`, and hides unexpected exception text from clients. 2.2.0 fixed CVE-2026-59951 (HTTP sessions; not used here). Upper bound because 3.x may break the decorator API. |
| Engine | `ectype-data>=0.1.0,<0.5` (tested with 0.1.1, 0.2.0, 0.3.0, 0.3.2 and 0.4.0, formats 0.4.0 and 0.5.0) | The contract test is the gate for widening the range. |
| Python | 3.11 to 3.13 | Same as the engine. The suite runs on 3.11.9, 3.12.2 and 3.13.2. |

## Tools

Seven tools, verb-first, each with one job. Every result is a small JSON object (file paths,
counts, names, verdicts), returned as `structuredContent` with an `outputSchema`, and as compact
JSON text in `content` for older clients. No result ever contains table rows. Hard cap: 16,000
characters per result; lists are truncated with a count of what was left out.

| Tool | Does | Annotations |
| --- | --- | --- |
| `create_table_from_spec` | spec (no data) -> fingerprint `.dfp` + rows file + checks | write, idempotent, closed world |
| `profile_table` | real table -> fingerprint `.dfp` + description | write, idempotent, closed world |
| `generate_rows` | fingerprint -> rows file | write, idempotent, closed world |
| `validate_rows` | rows file (+ optional real holdout) vs fingerprint -> verdict | read-only, closed world |
| `compare_fingerprints` | fingerprint vs fingerprint -> drift verdict | read-only, closed world |
| `describe_table` | real table -> description, writes nothing | read-only, closed world |
| `inspect_fingerprint` | fingerprint -> description | read-only, closed world |

"write" means `readOnlyHint=false, destructiveHint=true` (true because `overwrite=true` can
replace a file), `idempotentHint=true` (same arguments give the same rows file, byte for byte;
a rewritten `.dfp` differs only in the creation time the engine records in its manifest),
`openWorldHint=false` everywhere. A one-shot tool earns its place: the owner's use case is "N rows
shaped like this", and author, generate and validate are one decision for an agent. There is no
separate `author_fingerprint`: `create_table_from_spec` writes the `.dfp` too, and
`generate_rows` makes more rows from it later.

### Inputs

All paths are strings, absolute or relative to the first allowed root. Output formats: `.csv`,
`.parquet`. Input tables: `.csv .tsv .parquet .pq .arrow .feather .ipc .json .ndjson .jsonl`.

- `create_table_from_spec(spec | spec_path, output_path, rows=1000, seed=0, fingerprint_path=None, overwrite=false)`
  - exactly one of `spec` (object) or `spec_path` (a `.json` file holding the same object).
  - `fingerprint_path` defaults to `output_path` with the suffix `.dfp`.
- `profile_table(table_path, fingerprint_path=None, constraints=[], derived={}, exclude_columns=[], personal_columns=[], joint="gaussian_copula", policy="standard", overwrite=false)`
  - `joint`: `gaussian_copula` (fast default) or `chain_copula` (closest to the source, slower).
  - `policy`: `standard` or `strict`. `research` is not offered: it weakens privacy defaults.
  - `personal_columns` forces the `pseudonym` role; `exclude_columns` the `excluded` role. No
    override can keep the real values of a column the engine pseudonymised.
- `generate_rows(fingerprint_path, output_path, rows=1000, seed=0, overwrite=false)`
- `validate_rows(fingerprint_path, table_path, holdout_path=None, sensitivity="standard")`
- `compare_fingerprints(reference_path, candidate_path, sensitivity="standard")`
- `describe_table(table_path)`
- `inspect_fingerprint(fingerprint_path)`

`sensitivity` is `strict | standard | lenient`, as in the engine.

### The spec

The spec is the engine's authoring spec (`ectype.authoring.build_from_spec`), so a spec written
for this server also works with `ectype author`. The server publishes a strict JSON Schema for
it (enumerated `type`, `dist`, `kind`, `dtype`; one flat column object; `additionalProperties:
false`) and validates it itself, so a mistake comes back as one actionable message naming the
column and the fix, often with a hint (for example: lognormal takes `mu`/`sigma` of the log; a
median of M is `mu = ln(M)`). Accepted, beyond the published schema, for spec files written for
the CLI: a `params` object per numeric column, `build` options, dict-form constraints.

Column types: `numeric` (`dist` = normal(mean, sd), lognormal(mu, sigma, shift), gamma(shape,
scale, loc), beta(a, b, lo, hi), uniform(lo, hi), poisson(mean), negbinom(mean, r, shift);
optional `decimals`, `dtype` Int64/Float64), `categorical` (`probs`), `boolean` (`p`),
`datetime` (`start`, `end`), `identifier` (`kind` int_sequence/uuid4). Any non-identifier may
have `missing`. Top level: `name`, `columns`, `derived`, `constraints`, `correlations`.

Derived columns: the engine stores a mapping-form derived column as Float64 and turns text
results into empty cells without an error, so the server infers each derived column's type from
the expression (comparisons and `is_null` give Boolean; text values of `lookup`/`step` give
String; whole-number lookups, `floor`, `ceil`, `round(x)` and calendar parts give Int64) and
passes the engine's list form with an explicit dtype. A derived value may also be written
`{"expression": ..., "dtype": ...}` (a server extension; `inspect_fingerprint` returns the
engine-format spec).

Recipes the tool description teaches (each verified against the engine): a repeating key (a
customer on many orders) as a whole-number uniform; a date a few days after another with two
`date_diff_days` rules; a count of at least 1; a category-dependent amount with
`lookup(category, ...) * factor`. What the spec cannot say goes to `ENGINE-GAPS.md`, not into
server-side workarounds: the fingerprint stays the single source of truth, so `generate_rows`
from the saved `.dfp` reproduces exactly what `create_table_from_spec` made.

### Results

Common fields are named the same everywhere (`output_path`, `fingerprint_path`, `rows`, `seed`,
`columns`). Columns are `{name, dtype}` (plus `type`, `role`, `nulls`, `distinct` when
describing).

- `create_table_from_spec`: `summary` (one line: what was written, which checks are off, the
  validation verdict) and `spec_status` first (`matches`; `differs` when a check that no rule
  explains is off; `rules_shifted` when only checks on columns that rules use are off), then
  paths, rows, seed, columns, `validation` (engine verdict, compact), `checks` (requested vs
  achieved for each spec column and correlation, failed ones first; a flag or category against
  another column is shown as group medians or shares, since ties cap its rank correlation;
  `by_rules` on columns that rules use, with a suggested value to state instead), `notes`.
  Checks are computed by the server on the generated rows of an authored spec. Validation alone
  cannot see rule distortion: an authored fingerprint's targets are measured after the rules,
  so `validation.passed` can be true while a check is off; `spec_status` exists for that reason.
- `profile_table`: fingerprint path, the description below, target counts.
- `generate_rows`: `summary`, `spec_status` (null for a fitted fingerprint), output path,
  rows, seed, columns; plus `checks` when the fingerprint was authored from a spec (never for a
  fitted one).
- `validate_rows`: `passed`, counts per section (structure, rules, sealed, calibration, holdout),
  up to 5 failure reasons and the worst target ids, notes. A CSV is read with the fingerprint's
  dtypes (re-inferring them turns labels such as "001" into integers and fails the structural
  check for no reason).
- `compare_fingerprints`: `verdict` (`no_drift | drift | inconclusive`), counts, top 5 columns and
  pairs with scores, schema changes (added/removed columns, type and role changes, category
  changes as counts only), policy warnings.
- `describe_table` / `inspect_fingerprint`: rows and columns, per column `{name, dtype, type,
  role, nulls, distinct}`, `personal_columns`, `identifier_columns`, `reference_columns`,
  `excluded_columns`, `relationships` (short strings: orderings, computed columns, sums, entity
  groups, weekly patterns), `suggested_rules`, warnings. `inspect_fingerprint` adds origin
  (`authored | fitted`), policy, joint model, versions, confirmed rules, and the spec for an
  authored fingerprint (capped).

## Safety model

The threat: the agent is not fully trusted (it may follow injected instructions from content it
read), the files are the user's, and real tables may hold personal data. The server must not
become a way to read or write outside what the user granted, to run code, to reach the network,
or to move real cell values into the conversation.

1. **Path confinement.** Allowed roots are fixed at start-up (`--root`, repeatable; default: the
   working directory), resolved once. Every path argument is resolved (`..` and symlinks or
   junctions followed) before the check; anything outside every root is refused, as are NUL
   bytes, Windows device names, alternate data streams (`:` after the drive) and directories.
   Relative paths resolve against the first root. Missing parent directories are created only
   inside a root. Known limits: paths are checked, then opened by name, so a link swapped in
   between can win that race; a hard link inside a root that points at a file outside it cannot
   be told apart from an ordinary file and would be read (writes replace the directory entry,
   so they never write through it); on file systems without hard links the no-clobber move
   falls back to check-then-replace.
2. **No silent overwrite.** An existing output is refused unless `overwrite=true`. All outputs of
   a call are checked before anything is written; each is written to a temporary file in the
   target directory and moved into place at the end (no-clobber when `overwrite=false`). A
   failed call leaves no partial files.
3. **Limits** (defaults, CLI flags): rows per call 1,000,000 (`--max-rows`), cells per call
   (rows x columns) 50,000,000 (`--max-cells`), input table file 256 MB (`--max-input-mb`),
   fingerprint file 64 MB (`--max-fingerprint-mb`), spec 256 KB and 500 columns, result 16,000
   characters. One heavy job at a time (a capacity limiter of 1); calls queue.
4. **No network, no code execution.** The server makes no network requests and never evaluates
   input: expressions go to the engine's closed grammar (no `eval`), loading a fingerprint never
   runs code (engine guarantee), spec files are parsed as JSON only. stdio is the only transport;
   no port is opened.
5. **No real cell values in results.** For user tables, holdouts and fitted fingerprints, results
   carry counts, names, dtypes, roles, target ids and verdicts only. Expressions taken from a
   fitted fingerprint (suggested bounds, lookup tables) have their literals masked
   (`quantity >= <value>`). Category changes in drift are counts. Error text from reading a user
   table (parsers quote cells) is replaced by a generic message; the detail goes to stderr only.
   Value statistics (`checks`) are computed only for rows generated from an authored spec. The
   engine's privacy defaults stay on: `research` is not offered and pseudonymised columns cannot
   be switched back to real values.
6. **Logging** goes to stderr (never stdout, which carries the protocol), at WARNING by default,
   and never includes cell values.

## Error model

- Tool execution errors (`isError: true`, message for the model) for everything a model can fix:
  bad paths, existing files, limits, spec mistakes, infeasible rules, unreadable tables, engine
  errors. Raised as `ToolError` with one or two sentences: what is wrong, then what to do.
  `Error executing tool <name>: ` is the SDK's prefix.
- Argument schema violations are reported by the SDK the same way (pydantic text).
- Protocol errors only for unknown tools and malformed requests (SDK).
- Anything unexpected: the SDK returns `Error executing tool <name>` without the exception text
  and logs the traceback to stderr. Nothing internal leaks.

## Package layout

```
src/ectype_mcp/
  __init__.py   version
  __main__.py   CLI: parse flags, configure stderr logging, run stdio
  config.py     Limits, Settings, argument parsing
  sandbox.py    path confinement, input/output checks, atomic no-clobber writes
  errors.py     UserFacingError family, engine-error translation, message sanitising
  results.py    compact JSON + structured CallToolResult, size cap, list truncation
  engine.py     the only module that imports ectype: every engine call the server makes
  spec.py       spec JSON Schema, validation with hints, conversion, requested-vs-achieved checks
  summaries.py  safe summaries of fingerprints, validation and drift reports; literal masking
  tools.py      the seven tools: descriptions, schemas, annotations, orchestration
  server.py     build_server(settings) -> MCPServer; instructions; schema tidy-up
```

The engine is reached only through `engine.py`. `test_public_api_only.py` parses every module
with `ast` and fails on: an `ectype` import outside `engine.py`; any import from a module not on
the allowlist (`ectype` and the documented `ectype.authoring.build_from_spec`); any imported
name starting with `_`. `test_engine_contract.py` calls every function in `engine.py` against
the installed engine and asserts every attribute the summaries read, so an engine change that
breaks the server fails there first.

## Test plan

- Unit: sandbox (escapes via `..`, absolute paths, symlinks and junctions, other drives, device
  names, streams, NUL; overwrite refusal; atomic writes), limits (rows, cells, file sizes, spec
  size), spec (every column type, every dist, every common mistake gives the intended message),
  checks, summaries (literal masking; no values from a fitted fingerprint), results (size cap).
- Tools in process (`mcp.Client(server)`): each tool's success path and error paths; a privacy
  test that plants distinctive values in a real-looking table and asserts none appears in any
  result or error.
- End-to-end: start `python -m ectype_mcp --root <tmp>` over stdio with `mcp.Client`, list tools,
  then `create_table_from_spec` -> `generate_rows` -> `validate_rows`, in the 2026-07-28 mode and
  the legacy handshake mode; determinism (same seed, same bytes).
- Tables stay under 50,000 rows; `POLARS_MAX_THREADS=4`; one test suite at a time.

## Cold-start experiment

Two workers who see only the tool list (`tools/list` as a model receives it, plus the server
instructions) each attempt three different data requests through a stdio client script. We
record first-attempt success, attempts to success, and every error or misunderstanding, then fix
descriptions and messages and record the engine gaps. Results: `docs/cold-start-experiment.md`.

## Open questions (deferred, not in 0.1.0)

- JSON or JSON-lines output for web fixtures; HTML report files.
- Scenarios (`mutate`), multi-table (`relational`), time series as tools.
- Streamable HTTP transport (would open a port; not needed for a local tool).
- Holdout splitting inside `profile_table` for one-call real evidence.
