# Engine gaps found while building ectype-mcp

For the engine team. Each entry says what an agent asked for, what the authoring spec (or the
engine) could not say, how the server copes today, and a proposed addition. Nothing in the
engine was changed. The server never models data on its own: every workaround below is written
in the spec format the engine already accepts, so the saved fingerprint reproduces exactly what
the server produced.

Engine examined: `ectype-data` 0.1.0, fingerprint format 0.4.0. **[seen]** marks a gap that a
participant hit in the cold-start experiment (`cold-start-experiment.md`); **[verified]** marks
behaviour reproduced with a script against the engine while building.

## 1. A date or time some interval after another, with a chosen gap [seen] [verified]

- **Asked:** "ship dates 1 to 7 days after order dates", "churn date after signup", "resolved
  between 1 hour and 5 days after creation, faster for high priority", "report date 0 to 30
  days after the incident".
- **Spec cannot say:** a datetime column defined relative to another. Expressions refuse date
  arithmetic (`order_date + 3` fails with `'+' expects num, got date column`), so a derived
  date is impossible, and datetime columns are only uniform between `start` and `end`.
- **Today:** both columns get ranges and two rules bound the gap:
  `date_diff_days(ship_date, order_date) >= 1` and `<= 7`. It works, but the gap is uniform
  within the window and most drawn rows are rejected: acceptance was 1.9% for a one-year range
  and a 7-day window, 4% for the tickets request. Rejection that heavy also distorts every other
  column the rules touch (priority shares in the tickets request moved from 50/35/15 to
  68/28/4). A gap that depends on a category needs one rule per category.
- **Proposed:** a relative datetime column compiled to the `difference` transform the profiler
  already uses for fitted data (`end = start + gap`, gap modeled):
  `{"name": "ship_date", "type": "datetime", "after": "order_date", "gap": {"unit": "days", "dist": "negbinom", "mean": 3, "r": 2, "shift": 1}}`,
  with an optional `"by": "priority"` for per-category gap parameters. Also allow
  `date + number` (days) and `timestamp + number` (a stated unit) in derived expressions.

## 2. A key that repeats, with realistic activity per key [seen]

- **Asked:** "orders from 5,000 customers (many orders per customer)", "readings from 200
  devices", "8,000 riders", "2,500 policies".
- **Spec cannot say:** a reference key with a group-size distribution. Identifiers are unique
  (`int_sequence`, `uuid4`); the `reference` role exists only for fitted data.
- **Today:** a whole-number uniform column (`lo 0.5, hi 5000.5, decimals 0, dtype Int64`).
  Activity per key is Poisson-like (2 to 23 orders per customer, no heavy buyers), not every
  key appears (7,652 of 8,000 riders), and validation treats the key as a number, not by group
  sizes.
- **Proposed:** `{"name": "customer_id", "type": "reference", "keys": 5000, "group_size": {"dist": "negbinom", "mean": 10, "r": 1}}`,
  compiled to the existing reference-key model (group sizes, fresh keys).

## 3. A text-valued derived column silently becomes empty [verified]

- **Asked:** a weekday name or a size band through `lookup(...)` or `step(...)` with text
  values, written in the mapping form `{"wd": "lookup(weekday(day), 1, 'Mon', ...)"}`.
- **Engine behaviour:** the column is created as `Float64` and every value is null, with no
  error. Comparisons (`amount > 100`) and `is_not_null(...)` are stored as 0.0/1.0 floats, and
  `floor(...)` or a lookup of whole numbers stays Float64.
- **Today:** the server infers the type from the expression (comparison and `is_null` give
  Boolean; text values of `lookup`/`step` give String; whole-number lookups, `floor`, `ceil`,
  `round(x)` and calendar parts give Int64) and passes the list form with a dtype. Its checks
  flag a derived column that is empty in every row.
- **Proposed:** infer the derived column's dtype from the expression's type (the type checker
  already computes it), and raise when a value cannot be cast instead of writing nulls.

## 4. Whole numbers and whole days spread evenly [seen] [verified]

- **Asked:** "level 1 to 5", "grade 9 to 12", "a rating 1 to 5", "readings over one week".
- **Spec cannot say:** a discrete uniform. `uniform` with `decimals: 0` rounds a continuous
  uniform, so the two end values get half the weight of the others (with `lo 1, hi 6`, 1 and 6
  each came out at about 10% instead of 16.7%). Date ranges behave the same way: from
  2024-01-01 to 2024-01-10, the first and last day each held about 5.5% of 100,000 rows against
  about 11% for the other days.
- **Today:** the description teaches `lo 0.5, hi N + 0.5`; the server notes integer bounds with
  `decimals: 0`. For dates there is no workaround that keeps a Date column.
- **Proposed:** `dist: "randint"` (inclusive integer bounds); dates uniform over whole days from
  `start` to `end` inclusive.

## 5. A distribution or value that depends on a category or a flag [seen] [verified]

- **Asked:** "price by plan (0, 29, 299)", "salary rising with level", "fraud amounts are
  higher", "seats: 1 for free accounts, more for larger plans", "follow-up blood pressure 10
  lower in the treatment arm".
- **Spec cannot say:** per-category parameters, or a conditional value. Correlations are rank
  correlations through a Gaussian copula; with a rare flag the reachable rank correlation is
  small (a latent 0.5 between a 0.5% fraud flag and the amount shows as a rank correlation of
  0.09), although the effect on the flagged rows is large (median 125 against 33).
- **Today:** `lookup(category, ...)` in a derived column sets a value per category; multiplying
  by a numeric factor column spreads it. Booleans cannot be used there: `lookup` keys must be
  numbers or text, and arithmetic on booleans is refused (`amount * (1 + 4 * is_fraud)` fails
  with `'*' expects num, got boolean column`; `lookup(flag, true, 5, 1)` fails with "the keys
  must be all numbers or all strings"), so the flag has to be a two-label categorical. There is
  no `if`/`when` and no null literal; an empty value comes only from a `lookup` without a
  default.
- **Proposed:** `{"dist": "lognormal", "by": "plan", "params": {"free": {...}, "pro": {...}}}`
  compiled to conditional marginals; booleans in arithmetic (true = 1) and as `lookup` keys; a
  `when(cond, a, b)` function and a usable `null`.

## 6. Helper columns cannot be hidden [seen]

- **Asked:** any of the per-category recipes in entry 5, or "loan amount 10% to 40% of income"
  (a ratio column times income).
- **Spec cannot say:** that a column is an input only. Every spec column is written to the
  output, so the factor or ratio column stays in the table the user receives.
- **Proposed:** `"output": false` on a column. The engine already generates hidden columns for
  transforms (`__delta__*`), so the machinery exists.

## 7. Shares that hold after the rules [seen] [verified]

- **Asked:** "20% of accounts churned, with a churn date after signup", "5% discontinued, and
  discontinued products have zero stock", "priority 50/35/15" alongside priority-dependent
  rules.
- **Engine behaviour:** rules are enforced by rejection, and a stated share describes the rows
  before rejection. Stating 20% churn gave 3.7% (two rules interacting), stating 5%
  discontinued with the rule `not discontinued or stock_quantity == 0` gave 1.2% (re-run with
  the participant's spec), and the tickets priorities moved from 15% to 4% high.
  An authored fingerprint's targets are measured after rejection, so `validate` passes either
  way: it cannot see the distortion.
- **Today:** the server compares stated with achieved values on the generated rows, marks the
  checks on columns that rules use (`by_rules`), and suggests a value to state instead (one step
  on the log-odds scale for a share or a missing rate, a per-label reweighting for a
  categorical). The agent has to call again with the suggested value.
- **Proposed:** keep the stated distributions as a separate target set, and let `calibrate`
  (or authoring itself) adjust the parameters until the shares after rejection match them;
  report the acceptance rate in the authoring result.

## 8. Timestamps on a step, and series per entity [seen]

- **Asked:** "hourly electricity meter readings", "trade date on business days", "one reading
  per meter per hour".
- **Spec cannot say:** a timestamp step (values are continuous, to the microsecond; 0.03% of
  rows fell on the hour), or one row per entity and period. The engine has temporal panels for
  fitted data, but specs cannot author them.
- **Today:** a Date column plus an hour column (`uniform lo -0.5, hi 23.5, decimals 0`), and a
  rule such as `weekday(trade_date) <= 5` for business days. Rows still repeat an entity and
  period by chance (945 of 15,000 meter readings).
- **Proposed:** a `step` (or `unit`) on datetime columns (`"step": "1h"`), and an authored panel
  (`entities` by `periods`) compiled to the existing temporal panel model.

## 9. Names, e-mail addresses and other text-like columns

- **Asked:** "customer names and e-mails" for a demo table (a common request; it was declared
  unsupported in the tool description, so no participant tried it).
- **Spec cannot say:** any text column other than a categorical with listed labels or a UUID.
  The guide lists identifier kind `string_token` for authoring, but the code accepts only
  `int_sequence` and `uuid4`: guide and code disagree.
- **Proposed:** stand-in token columns in specs (`{"type": "token", "format": "email"}`),
  reusing the pseudonym generator; implement `string_token` for authoring or drop it from the
  guide.

## 10. Lognormal and gamma by the numbers people know [verified]

- **Asked:** "prices with a median of 30", "amount mean 80, sd 40".
- **Spec cannot say:** lognormal by median, or by mean and sd. A model that writes
  `"mean": 30` gets `lognormal has no parameter 'mean'; parameters are ['shift', 'mu', 'sigma']`.
- **Today:** the server's message explains `mu = ln(median)` and offers gamma with
  `shape = (mean/sd)^2`, `scale = sd^2/mean`. No participant hit it once the description
  showed a lognormal with `mu` in the example.
- **Proposed:** accept `median` (with `sigma`) and `mean`/`sd` for lognormal and gamma.

## 11. Mixtures and exact counts [seen]

- **Asked:** "a tip, often zero", "most products have 0 to 20 units, a few have hundreds",
  "exactly 0.5% fraud", "10% are managers" on 1,000 rows.
- **Spec cannot say:** a mixture or zero-inflated distribution, or an exact count. Rows are
  independent draws, so 10% of 1,000 came out as 87 managers.
- **Proposed:** `dist: "mixture"` (components with weights) or a `zero_share` on numeric
  columns; `"exact": true` on boolean and categorical columns (quota sampling per chunk).

## 12. Several linked tables

- **Asked:** "customers and their orders" as two tables.
- **Spec cannot say:** several tables with a foreign key; relational fingerprints come only from
  data (`RelationalProfiler`).
- **Proposed:** a relational spec (`tables` plus `relationships`) compiled to a relational
  fingerprint.

## 13. Smaller points

- **CSV round trip [verified].** `write_table` then `read_table` re-infers dtypes: a categorical
  with labels "001", "002", "010" is written as text and read back as `Int64` (1, 2, 10), and
  `validate` then fails its dtype check. The server reads CSV files with the fingerprint's
  dtypes before validating; a `read_table(..., like=fp)` in the engine would give every user
  the same.
- **negbinom with shift [verified].** `mean` is the mean before the shift, so `mean 1.5,
  shift 1` gives a column mean of 2.5. One sentence in the guide would prevent surprises.
- **Profiler `derived=` for a new column.** Observed by the contract test author: a derived
  column that does not exist in the source table gets no column schema and is not in
  `column_order`, although it is generated (appended last). Anything that counts or types
  columns from the manifest has to special-case it.
- **Joint model names.** `chain_copula` and `forest_copula` appear in the CLI reference but not
  in the profiling guide's table of `joint=` options or in the Python API page.
