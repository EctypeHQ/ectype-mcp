# ectype-mcp for agents

> An MCP server that makes realistic synthetic tables on this machine and checks them: one call
> writes the rows (.csv or .parquet) and a fingerprint (.dfp), and reports how the rows compare
> with what you asked for. Results are paths and short summaries, never rows.

## Tools

Paths: absolute, or relative to the first allowed folder (named in the server instructions).
Existing files are kept unless `overwrite: true`. Output tables: `.csv`, `.parquet`. Input
tables: `.csv .tsv .parquet .pq .arrow .feather .ipc .json .ndjson .jsonl`. Fingerprints: `.dfp`.

- `create_table_from_spec`: no data yet; you want N rows shaped like a description. Use it
  instead of writing NumPy code. Args: `spec` (object) or `spec_path` (.json file), exactly one;
  `output_path` (required); `rows` (default 1000); `seed` (0 to 4294967295, default 0);
  `fingerprint_path` (default: output_path with .dfp); `overwrite`.
- `generate_rows`: more rows, another size or seed, from a saved .dfp. Args: `fingerprint_path`,
  `output_path`, `rows` (default 1000), `seed` (default 0), `overwrite`. A .dfp made from a spec
  also gets `checks`.
- `validate_rows`: check a table against a .dfp (structure, every rule on every row, sealed
  targets). Args: `fingerprint_path`, `table_path`, optional `holdout_path` (real rows the .dfp
  was not made from), `sensitivity` (`strict | standard | lenient`). Writes nothing.
- `describe_table`: see a real table's structure without its values (types, roles, empty share,
  distinct counts, personal columns, keys, relationships, suggested rules). Arg: `table_path`.
  Writes nothing. A few seconds per 100,000 rows.
- `profile_table`: learn a .dfp from a real table, then use `generate_rows`. Args: `table_path`,
  `fingerprint_path` (default: table_path with .dfp), `constraints` (list of rules), `derived`
  ({column: expression string}), `exclude_columns`, `personal_columns`, `joint`
  (`gaussian_copula` fast default, `chain_copula` closest to the source, slower), `policy`
  (`standard | strict`), `overwrite`.
- `compare_fingerprints`: drift between two .dfp files, no data. Args: `reference_path`
  (baseline), `candidate_path`, `sensitivity`. Verdict `no_drift | drift | inconclusive`.
- `inspect_fingerprint`: what a .dfp holds; for one made from a spec, the spec itself (edit it
  and call `create_table_from_spec` again). Arg: `fingerprint_path`.

## Spec cheat sheet

Top level: `name` (default: output file name), `columns` (required, list), `derived`,
`constraints`, `correlations`. Not in the spec: rows and seed (tool arguments).

Columns (`name` and `type` always):

| type | keys |
| --- | --- |
| `numeric` | `dist` + its parameters; optional `decimals` (0 to 10), `dtype` (`Int64` or `Float64`), `missing` |
| `categorical` | `probs` {label: share}, shares sum to 1; optional `missing` |
| `boolean` | `p` (share of true); optional `missing` |
| `datetime` | `start`, `end`: both dates (`YYYY-MM-DD`, a Date column from start to end) or both timestamps (`YYYY-MM-DDTHH:MM:SS`, times from start up to end); optional `missing` |
| `identifier` | `kind`: `int_sequence` (1, 2, 3, ...; optional `start_value`) or `uuid4`; unique; no `missing` |

`missing`: share of empty cells, from 0 up to (not including) 1.

Numeric dists:

| dist | parameters | notes |
| --- | --- | --- |
| `normal` | `mean`, `sd` | |
| `lognormal` | `mu`, `sigma`, optional `shift` | median = shift + e^mu; a median of 30 is mu = ln(30) = 3.4; sigma 0.3 to 1.0 |
| `gamma` | `shape`, `scale`, optional `loc` | mean = loc + shape*scale; for a mean and sd: shape = (mean/sd)^2, scale = sd^2/mean |
| `beta` | `a`, `b`, optional `lo`, `hi` (default 0, 1) | |
| `uniform` | `lo`, `hi` | |
| `poisson` | `mean` | whole numbers |
| `negbinom` | `mean`, `r`, optional `shift` | whole numbers; smaller r is more spread (1 to 10 typical); the column mean is mean + shift |

Derived: `{"column": "expression"}`, computed on every row; may use earlier derived columns.
The type follows the expression: number; true/false for comparisons and `is_null`; text or
whole numbers from `lookup`/`step`; whole numbers from `floor`, `ceil`, `round(x)` and date
parts. To set it: `{"column": {"expression": "...", "dtype": "Int64"}}` (`Float64`, `Int64`,
`String`, `Boolean`). An empty input makes a derived value empty.

Constraints: a list of rule expressions every row obeys, e.g. `"age >= 18"`. Rows that break a
rule are redrawn. A rule passes when a value it uses is empty. Rules may use derived columns.
Flags are true/false: `"discontinued implies stock == 0"`, `"not churned"`.

Correlations: `[{"columns": ["a", "b"], "rho": -0.3, "method": "spearman"}]`. `rho` strictly
between -1 and 1. `method`: `spearman` (default, rank correlation of the values) or `latent`
(strength of the underlying link, for rare booleans and categories). Only non-identifier,
non-derived columns. For a categorical, higher means later in its `probs` order; for a boolean,
true.

Expressions (derived and constraints): `+ - * / %`, `== != < <= > >=`, `and`, `or`, `not`,
`x in [...]`, `round(x, n)`, `abs`, `min`, `max`, `floor`, `ceil`, `log`, `exp`, `sqrt`,
`coalesce`, `is_null`, `is_not_null`, `year`, `quarter`, `month`, `week`, `day`, `weekday`
(Monday is 1), `date_diff_days(a, b)` (days from b to a), `lookup(x, key1, value1, ...,
[default])`, `step(x, v0, cut1, v1, ...)` (v1 from cut1 on, cut included). Text in quotes.
`lookup` keys are numbers or text (not true/false); its values are literals. No date arithmetic
(`order_date + 3` fails).

Example (from the tool description):

```json
{"name":"orders","columns":[
 {"name":"order_id","type":"identifier","kind":"int_sequence"},
 {"name":"customer_id","type":"numeric","dist":"uniform","lo":0.5,"hi":5000.5,"decimals":0,"dtype":"Int64"},
 {"name":"order_date","type":"datetime","start":"2024-01-01","end":"2024-12-31"},
 {"name":"ship_date","type":"datetime","start":"2024-01-02","end":"2025-01-07"},
 {"name":"quantity","type":"numeric","dist":"negbinom","mean":1.5,"r":3,"shift":1},
 {"name":"unit_price","type":"numeric","dist":"lognormal","mu":3.4,"sigma":0.6,"decimals":2},
 {"name":"channel","type":"categorical","probs":{"web":0.7,"store":0.3}},
 {"name":"returned","type":"boolean","p":0.03}],
 "derived":{"total":"round(quantity * unit_price, 2)"},
 "constraints":["date_diff_days(ship_date, order_date) >= 1","date_diff_days(ship_date, order_date) <= 7"],
 "correlations":[{"columns":["quantity","unit_price"],"rho":-0.3}]}
```

## Recipes

- Whole numbers spread evenly from 1 to N (a key that repeats, like customers over orders):
  `uniform` lo 0.5, hi N+0.5, `decimals` 0, `dtype` Int64. (lo 1, hi N gives 1 and N half the
  weight.)
- Whole numbers 1 to 5 with fewer at each higher value: `beta` a 1, b 2, lo 0.5, hi 5.5,
  `decimals` 0, `dtype` Int64 (shares about 0.36, 0.28, 0.20, 0.12, 0.04; b 3 is steeper).
- Date some days after another: give both ranges and bound `date_diff_days(later, earlier)`
  with two rules (most drawn rows are redrawn; that is expected). For hours, `date_diff_days`
  gives fractions of a day (1 hour = 0.0417).
- Hourly or daily readings: timestamps are continuous, so use a Date column plus an hour column
  (`uniform` lo -0.5, hi 23.5, `decimals` 0, `dtype` Int64).
- Value present for only some rows (churn_date for 20% of accounts): `churn_date` with
  `missing` 0.8, and derive the flag `{"churned": "is_not_null(churn_date)"}`. A rule on that
  column (churn after signup) removes some filled rows, so lower `missing` until the checks show
  the share you want.
- A number that rises with another: a correlation (no extra column).
- A number set by a category (price by plan):
  `"lookup(plan, 'free', 0, 'pro', 29, 'enterprise', 299)"`; to spread it, multiply by a numeric
  factor column (lognormal mu 0, sigma 0.2), which stays in the output.
- Empty for some categories: `lookup` without a default is empty for keys it does not list, so
  `"round(2.5 + 1.2 * km, 2) * lookup(status, 'done', 1)"` is empty for other statuses.
- A flag that makes another column larger or rarer (fraud amounts, card-not-present): a
  correlation with `method` latent, about 0.3 to 0.7; checks show the effect as medians or
  shares per flag value.
- Counts: `poisson`, or `negbinom` for more spread; negbinom `shift` 1 makes the minimum 1 (the
  mean is then mean + 1).
- Business days: a rule `weekday(trade_date) <= 5`.

## Reading results

1. `summary`: one line. What was written, how many checks are off and the first one, the
   validation verdict. Act on it first.
2. `spec_status`:
   - `matches`: every check passes. Done.
   - `differs`: a check that no rule explains is off. Fix the spec and call again with
     `overwrite: true`.
   - `rules_shifted`: only checks on columns that rules use are off.
   - `null` in `generate_rows` for a fingerprint fitted to real data (no spec to compare with).
3. `checks`: `{item, asked, got, ok, by_rules}` per column and correlation (`"a ~ b"`), failed
   ones first. `by_rules: true` means a rule uses the column: rules redraw rows, so the stated
   value describes rows before the rules. An off share then says what to state instead, e.g.
   `"got": "0.872 (to land at 0.8 after the rules, try missing 0.701)"`. Follow it only if the
   stated value was your target, not a value you chose to make a rule work. A flag or category
   against another column is shown as medians or shares per group. A derived column empty in
   every row is reported as a failed check.
4. `validation`: `passed`, `structure`, `rules` ("2/2 hard rules hold on every row"), `sealed`
   (evidence held back from the generator), `calibration` (what it was tuned on), `holdout`,
   up to 5 `failure_reasons`, `worst_targets`. In `worst_targets`, d/tol above 1 means one
   statistic is outside its own tolerance; the verdict allows a few chance misses. Validation
   measures rows after the rules, so it can pass while a check is off: read `spec_status`.
5. `notes`: for example "98% of the rows drawn broke a rule and were redrawn".

Shares land within sampling noise (about 2 to 3 points either way at 1,000 rows), not exactly.
Same spec (or .dfp), rows and seed give the same file.

## Common errors and fixes

| Message starts with | Fix |
| --- | --- |
| `... already exists. Pass overwrite=true to replace it` | Add `"overwrite": true`, or choose another path. |
| `... is outside the folders this server may use` | Use a path inside an allowed folder (relative paths start at the first one). |
| `Give exactly one of spec ... or spec_path` | Pass one of them, not both, not neither. |
| `Spec error in column 'x': lognormal has no parameter 'mean'` | lognormal takes `mu` (ln of the median) and `sigma`; or use gamma with shape and scale. |
| `Spec error in column 'x': unknown type "email"` | No free text, names or e-mail addresses. Use `identifier` (uuid4) or `categorical` with stand-in labels. |
| `Spec error: derived column 'x': '+' expects num, got date column` | No date arithmetic. Use two `date_diff_days` rules on two datetime columns. |
| `Spec error in correlations[0]: unknown column 'b'` | Name columns defined in `columns` (not derived). |
| `Spec error in correlations[0]: 'id' is an identifier and cannot be correlated` | Correlate only non-identifier columns. |
| `... cannot generate data ... acceptance rate 0.0000%` | A rule contradicts a column's range. Loosen or remove it, or widen the range. |
| `rows=... is over this server's limit` | Ask for fewer rows, or call again for another part with a different seed. |
| `... over this server's limit of ... cells per call` | Ask for at most the number of rows the message names. |
| `expects num, got boolean column` / `keys must be all numbers or all strings` | Booleans cannot be used in arithmetic or as `lookup` keys; make the flag a two-label categorical. |

## Not supported

Free text, names, e-mail addresses; exact counts; mixtures; time series per entity; timestamps
on a step; hiding helper columns (every spec column is written); one table referring to another;
per-category distributions other than `lookup` times a factor column. See `ENGINE-GAPS.md`.

## Limits (defaults; the server's start-up flags can change the first four)

Rows per call 1,000,000; cells (rows x columns) per call 50,000,000; input table file 256 MB;
fingerprint file 64 MB; spec 256 KB and 500 columns; result 16,000 characters (lists are cut
with a count of what was left out). One heavy job at a time; calls queue. The server
instructions state the row and cell limits in force.
