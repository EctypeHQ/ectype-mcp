# Cold-start experiment

Question: can a language model that has never seen this server write a correct call, from the
tool list alone, on the first try?

## Method

- **Participants:** eight fresh agents (Claude Opus subagents at medium effort), two per round,
  four rounds. Each saw only the tool list exactly as an MCP client hands it to a model (the
  server instructions plus every tool's name, title, description, input schema and
  annotations) and was told not to read the server's source, documentation or the engine.
- **Task:** three data requests each, in plain English, of the kind agents receive. Calls went
  through a real stdio MCP client (`scripts/call_tool.py`) to a real server process confined to
  the participant's own folder.
- **Recorded:** whether the first call returned without an error; whether the first attempt
  fully met the request (judged by the participant, who checked the output file with polars
  and counted any requirement the tools could not express as not met); attempts until the
  request was met (at most five); every error, misleading message and workaround.
- **Rounds:** after each round the descriptions, messages and checks were revised from the
  findings. Rounds 1 and 2 used the same six requests; rounds 3 and 4 each used six new
  requests that had not been seen when the descriptions were written, to measure whether the
  fixes generalise rather than fit the earlier requests.

## Results

| Round | Version | Requests | First call without error | First attempt fully met | Met eventually |
| --- | --- | --- | --- | --- | --- |
| 1 | initial descriptions | set 1 | 6 of 6 | 5 of 6 | 6 of 6 |
| 2 | after round 1 fixes | set 1 again | 6 of 6 | 4 of 6 | 6 of 6 |
| 3 | after round 2 fixes | set 2 (new) | 6 of 6 | 4 of 6 | 5 of 6 |
| 4 | after round 3 fixes | set 3 (new) | 6 of 6 | 6 of 6 | 6 of 6 |
| All | | 24 requests | 24 of 24 | 19 of 24 | 23 of 24 |

Every call in every round used `create_table_from_spec`; no participant needed another tool for
these requests, and no first call failed on the input schema or with a spec error.

### Per request

| Round | Request | First attempt | What happened |
| --- | --- | --- | --- |
| 1 | 50,000 e-commerce orders (customers, ship after order, totals, 3% returns) | met | Followed the example spec. Ship gap 1 to 10 days on every row; totals exact. |
| 1 | 10,000 patients (BP rises with age, readmission likelier for older and diabetic) | met | Readmission 30% for diabetic against 13% for others. |
| 1 | 5,000 SaaS accounts (price by plan, churn date for 20%) | not met, met on 2 | The description's own recipe for "a value present only when a flag is true" gave 3.7% churn instead of 20%, while `validation.passed` was true. |
| 1 | 20,000 card transactions (0.5% fraud, larger, card-not-present) | met | Fraud median $125 against $33; 85% of fraud card-not-present. |
| 1 | 1,000 employees (salary rising with level) | met | A helper column (`salary_factor`) stayed in the output. |
| 1 | 30,000 sensor readings (200 devices, humidity falls with temperature) | met | Rank correlation -0.60. |
| 2 | orders | met | |
| 2 | patients | met | |
| 2 | SaaS accounts | not met, met on 2 | 18.6% churn against "about 20%"; the checks then flagged the participant's deliberately compensated input as off. |
| 2 | card transactions | met | |
| 2 | employees | not met, met on 2 | The level recipe in the description was wrong (beta a 1.5, b 3 peaks at level 2), and the checks compared only mean and sd, so they did not catch it. |
| 2 | sensor readings | met | |
| 3 | 25,000 rides (fare formula, no fare when cancelled, ratings mostly 4 or 5) | met | A check falsely flagged the rounded rating mean (4.25 before rounding, 4.2 after). |
| 3 | 8,000 loan applications (default likelier with low scores) | met | Default 23.8% at scores of 600 or below, 0.8% above 750. |
| 3 | 12,000 support tickets (resolved 1 hour to 5 days later, faster for high priority) | not met, met on 2 | Per-priority gap rules redrew 96% of rows and moved high priority from 15% to 4%; the check offered no shares to state instead. |
| 3 | 3,000 products (price by category, discontinued have zero stock) | met | The participant pre-computed the share to state so 5% survived the rule. |
| 3 | 15,000 hourly meter readings | never met | Timestamps are continuous; nothing can make hourly ones. Settled for a date column plus an hour column. |
| 3 | 4,000 students (graduation year matches grade) | met | Graduation year matched the grade on every row. |
| 4 | 6,000 restaurant orders (fee by subtotal threshold, tip 10% to 20%) | met | |
| 4 | 2,000 vehicles (every Tesla electric, odometer higher for older) | met | `spec_status` was `rules_shifted` for a share the participant set only as a means; following the suggestion would have broken the make shares. |
| 4 | 10,000 web sessions (bounced exactly when one page) | met | |
| 4 | 5,000 insurance claims (approved never above claimed, empty when denied) | met | Helper columns stayed in the output. |
| 4 | 20,000 stock quotes (business days, close within 5% of open) | met | (ticker, date) pairs repeat; prices are not a series. |
| 4 | 1,500 trial participants (follow-up lower in the treatment arm, empty for dropouts) | met | |

### What changed between rounds

- After round 1: results lead with a one-line `summary` and a spec verdict, so a failed check
  is not hidden behind `validation.passed`; derived columns take a `dtype` and their types are
  inferred (comparisons and `is_null` are true/false, whole-number lookups are Int64); checks
  of a flag or category against another column report group medians or shares instead of a
  tie-capped rank correlation; the churn recipe was rewritten (derive the flag from the
  column's empty cells); the function list was completed.
- After round 2: checks on columns that rules use are marked `by_rules` and suggest a value to
  state instead; whole-number columns with few values report the share of each value; the
  level recipe was corrected (beta a 1, b 2); sampling noise and the semantics of empty values
  in rules were stated.
- After round 3: the boolean verdict became `spec_status` (`matches`, `differs`,
  `rules_shifted`), because a boolean read as contradictory in both directions; categorical
  shares get suggestions too; checks allow for rounding; labels are listed in the order
  correlations use; recipes for hourly readings and for empty values through `lookup` were
  added.
- After round 4 (not measured): three facts participants had to guess were stated (rules may
  use derived columns; an empty input makes a derived value empty; `step` includes its cut
  point) and suggestions now say to follow them only when the stated value was the target.
  Each was verified against the engine first.

### Caveats

- Small numbers: six requests per round. Round-to-round differences of one request are within
  what different participants and requests would give anyway.
- The participants are the same model family as the author of the descriptions, which may
  make the descriptions easier for them than for other models. They were also asked to verify
  their files carefully, which an agent in the field may skip.
- "Met" is the participant's judgement after checking the file. The orchestrator re-ran eight
  of the first attempts against later versions of the server to confirm the fixes; it did not
  re-check every participant's file.

## Tokens: one tool call against a NumPy script

Measured on request 1 of round 1: the same participant made the tool call first, then wrote
the NumPy/polars script it would otherwise have written, and ran both.

| | E-commerce orders (participant A) | Card transactions (participant B) |
| --- | --- | --- |
| What the agent writes: tool arguments (compact JSON) | 796 characters | 735 characters |
| What the agent writes: NumPy script | 1,677 characters, 45 lines | 2,287 characters, 65 lines |
| Script worked on the first run | yes | no (a NumPy datetime resolution error; fixed in one line) |
| What the agent reads back: tool result | 1,685 characters | 1,861 characters |

- Per table, the agent wrote about 0.3 to 0.5 times as many characters with the tool as with a
  script (roughly 200 tokens against 400 to 600, at about four characters per token), and got
  a check of every stated column and rule without writing checking code.
- The tool definitions cost context on every request of a conversation that has the server
  enabled: 18,019 characters for the 0.1.0 list (17,230 of compact tool JSON plus 789 of
  instructions; about 4,500 tokens). For a single small table that is more than the script
  saves; the saving per table only pays for it when an agent makes several tables, iterates on
  a spec, or when the client caches the tool list.
- The scripts did some things better: exact counts, heavy-tailed activity per customer, a ship
  gap drawn directly, rows sorted by date. The tool did others better: rank correlations
  without hand-written copula code, a saved fingerprint for more rows later, and a report the
  agent did not have to write.
- Counts are characters, measured exactly; token figures are estimates, not tokenizer counts.
