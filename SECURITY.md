# Security policy

## Reporting a vulnerability

Please report security problems privately through GitHub's
[private vulnerability reporting](https://github.com/EctypeHQ/ectype-mcp/security/advisories/new).
Do not open a public issue.

Include what you can:

- the `ectype-mcp` version (`ectype-mcp --version`) and the engine version;
- your operating system and file system (some checks differ on Windows and on network shares);
- a description of the problem and its impact;
- the tool arguments (a JSON object) or a small script that reproduces it.

We aim to acknowledge a report within three working days and to keep you informed as it is
investigated and fixed. Please give us reasonable time to release a fix before you disclose
publicly.

Problems in the engine itself (loading a `.dfp`, disclosure policies, the expression grammar)
belong to [Ectype's security policy](https://github.com/EctypeHQ/ectype/security/advisories/new).
If you are unsure which applies, report here.

## Threat model

- **Trusted:** the person who starts the server and chooses its `--root` folders and limits.
- **Not fully trusted:** the agent calling the tools. It may follow instructions injected by
  content it read, and it chooses every argument.
- **Protected:** the user's files outside the roots, the user's files inside the roots (from
  silent loss), and the cell values of real tables, which may hold personal data.

The server must never:

1. read or write outside the `--root` folders;
2. replace a file the agent was not told to replace, or leave a half-written file;
3. run code from its input, or reach the network;
4. move cell values of a real table into the conversation;
5. weaken the engine's privacy defaults;
6. use unbounded time, memory or disk on one call.

## What the server does about each risk

| Risk | Measure |
| --- | --- |
| Reading or writing outside the roots (1) | Roots are fixed at start-up and resolved once. Every path is checked as text first, then resolved (`..`, symlinks and junctions followed) and checked again; anything outside every root is refused, as are NUL and control characters, Windows device names, alternate data streams, reserved characters and directories. A backslash separates folders on every system, so `..\x.csv` is refused on Linux and macOS as it is on Windows. Missing parent folders are created only inside a root. |
| Replacing or corrupting files (2) | An existing output is refused unless `overwrite` is true. All outputs of a call are checked before anything is written. Each is written to a temporary file in the target folder and moved into place at the end, without replacing anything when `overwrite` is false. A failed call removes its temporary files. |
| Code execution and network (3) | Expressions go to the engine's closed grammar (no `eval`). Loading a fingerprint never runs code (an engine guarantee). Spec files are parsed as JSON only. The server makes no network requests; stdio is its only transport and it opens no port. |
| Cell values in results (4) | For real tables, holdouts and fitted fingerprints, results carry counts, names, dtypes, roles, target ids and verdicts. Literals in expressions from a fitted fingerprint are masked (`quantity >= <value>`). Category changes in drift reports are counts. Parser errors, which can quote cells, are replaced by a generic message; the detail goes to stderr. Unexpected exceptions reach the client without their text. Value statistics (`checks`) are computed only for rows generated from a spec. Logs go to stderr and never include cell values. |
| Privacy defaults (5) | The engine's `research` policy is not offered. Columns the engine pseudonymised cannot be switched back to real values; `personal_columns` can only add columns to that set. |
| Resource use (6) | Rows, cells, input file size, fingerprint size, spec size and result size are limited (see the README); one heavy job runs at a time. |

## Limits

- **An agent that also has a shell can already do anything the shell can.** The server confines
  its own tools; it does not sandbox the agent. The confinement matters when the server is the
  agent's only way to touch files.
- **Race windows.** Paths are checked when a call starts and used later. Before moving outputs
  into place the server checks again that each destination folder still resolves to the same
  place and that no file has appeared, but a process that can change the root folders while a
  call runs can still race a check. On file systems without hard links (for example FAT and some
  network shares) the no-clobber move falls back to check-then-replace, which leaves a small
  window in which a file created at the same moment can be replaced.
- **Hard links.** A hard link inside a root to a file elsewhere looks like an ordinary file and
  cannot be told apart, so the server will read it. Do not keep hard links to outside files in a
  root folder. (Writing replaces the link's directory entry; it does not write through the link.)
- **Personal columns are detected by column name and value pattern, and detection can miss
  columns.** A missed column is treated like any other; under the `standard` policy its labels
  are stored and generated once they occur often enough (ten times, per the engine's privacy
  guide). Check `personal_columns` and the roles in the `describe_table` or `profile_table`
  result, and name missed columns in `personal_columns` or `exclude_columns`.
- **Generated files are not results.** Results never carry cell values, but rows generated from a
  fitted fingerprint can contain category labels from the source table (labels that occur often
  enough to pass the policy). Treat generated files with the care the source deserves.
- **Synthetic data is not automatically anonymous.** Disclosure policies reduce risk; they are not
  differential privacy, and nothing here is a compliance determination.
- **Column names and file paths do appear in results.** They are treated as structure, not as
  values. Do not encode sensitive values in them.
- **Limits bound one call, not a session.** An agent can make many calls, each within the limits.

## Supported versions

`ectype-mcp` is in alpha. Security fixes are made on the latest release only.
