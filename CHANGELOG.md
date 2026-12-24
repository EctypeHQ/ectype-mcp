# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## 0.1.2 (2026-12-24)

### Changed

- Works with version 0.4 of the engine: the accepted range is now `ectype-data>=0.1.0,<0.5`.
  The tools and their inputs are unchanged. Engine 0.4 no longer stores two exact values per
  numeric column that 0.3.2 and 0.3.3 wrote into a fingerprint: profile a table again to get a
  fingerprint without them.

## 0.1.1 (2026-11-28)

### Changed

- Works with version 0.3 of the engine: the accepted range is now `ectype-data>=0.1.0,<0.4`
  (tested with 0.1.1, 0.2.0 and 0.3.0). The tools, their inputs and their results are
  unchanged. Engine 0.3 adds a data quality analysis of the table it fits; the engine shows it
  to whoever holds the data (`ectype quality DATA`) and stores it in a fingerprint only under
  the `research` policy, which the tools do not offer. The tools do not return it yet.

## 0.1.0 (2026-11-28)

First release.

### Added

- An MCP server, `ectype-mcp`, over stdio, built on the MCP Python SDK (`mcp>=2.3,<3`) and the
  Ectype engine (`ectype-data>=0.1.0,<0.3`). Speaks MCP specification 2026-07-28 and older
  revisions back to 2024-11-05 through the SDK's version negotiation. Python 3.11 to 3.13.
- Seven tools:
  - `create_table_from_spec`: a short JSON spec, no data, to a rows file (`.csv` or `.parquet`),
    a fingerprint (`.dfp`) and a check of the rows against the spec, in one call.
  - `profile_table`: learn a fingerprint from a real table, with optional rules, derived
    columns, excluded and personal columns, joint model (`gaussian_copula` or `chain_copula`)
    and policy (`standard` or `strict`).
  - `generate_rows`: rows from a fingerprint; same fingerprint, rows and seed give the same file.
  - `validate_rows`: structure, every rule on every row, sealed targets and an optional real
    holdout.
  - `compare_fingerprints`: drift between two fingerprints, with no data.
  - `describe_table`: a real table's structure, roles, personal columns and relationships,
    without its values.
  - `inspect_fingerprint`: what a `.dfp` holds, including the spec it was made from.
- Spec validation by the server against a published JSON Schema, with one actionable message
  per mistake naming the column and the fix (for example, how lognormal `mu` relates to a
  median).
- Type inference for derived columns (Boolean, String, Int64, Float64) and an explicit
  `{"expression": ..., "dtype": ...}` form, so text and true/false results are not lost.
- Results that lead with a one-line `summary` and `spec_status` (`matches`, `differs`,
  `rules_shifted`); `checks` comparing stated with achieved values per column and correlation;
  `by_rules` marks for columns that rules use, with a suggested value to state instead.
- Structured results (`structuredContent` with an `outputSchema`) plus compact JSON text, capped
  at 16,000 characters; tool annotations (read-only, destructive, idempotent, closed world).
- Safety: path confinement to `--root` folders (symlinks, junctions and `..` resolved), no
  silent overwrite, atomic writes, limits on rows, cells, file sizes and spec size, one heavy
  job at a time, no network, no code execution, no real cell values in results, engine privacy
  defaults kept (`research` policy not offered).
- Command-line flags: `--root`, `--max-rows`, `--max-cells`, `--max-input-mb`,
  `--max-fingerprint-mb`, `--log-level`, `--version`.
- `scripts/call_tool.py`, a stdio client for listing and calling the tools.
- Documentation: README, SECURITY, a guide for agents (`docs/for-agents.md`), the design
  (`docs/DESIGN.md`), the cold-start experiment (`docs/cold-start-experiment.md`) and the engine
  gaps (`docs/ENGINE-GAPS.md`).
