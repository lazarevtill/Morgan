# Nonnegative recall limits

SDK and CLI maintainers can use this test to decide whether to reject negative
result counts. The CLI describes `--top-k` as a maximum. At
`9226100f5596468749b3f58f12690eca59c704ae` the query accepts an integer, keyword
search doubles it and [SQLite treats negative limits as unbounded][sqlite].
[Python then counts a negative slice endpoint from the end][slice]. Predict four
returns at −1 on five eligible keyword matches without facts. MCP already has a
separate 1–20 contract. Keep that as a control.

## Panels and simpler alternatives

Benchmark engineers should record the baseline before changing product code.
Use fresh temporary homes, no providers, the `none` embedding backend, fixed aware
times, fixed IDs and two owners. Seed personal, requested and unrelated project
names with overlapping keywords through the gate. Use these disjoint panels.

- Development seed 14011 uses 40 matching items per project with ASCII content.
- Confirmation seed 27397 uses 48 per project, distinct Unicode content, explicit
  corrections, a supported fact and a historical cutoff.

Use three paths, SDK construction followed by gate recall, CLI JSON and the
in-process MCP recall tool. Test project, project plus personal and all projects.
Test −100, −2, −1, 0, 1, 8, 20, 21, 32, 64, 100 and omitted width for 108 cases per
panel. Record input hashes before scoring. Never reuse real configuration or data.

Retain the current CLI and SDK behavior for zero, every positive control and
the default. Preserve exact ordered content, abstention and provenance. Keep
MCP's current errors as well as successes. Compare a simple caller refusing
negative integers before dispatch. Clamping to zero avoids evidence but silently
changes an invalid request. A CLI-only parser leaves SDK callers unchanged.
A fixed maximum of 20 would change existing personal callers. Neither meets the
contract under test.

## Decision rule

Reviewers should require **all cases** on both panels. Count a negative CLI request
as correct only if it fails before memory construction, prints an actionable error,
emits a single JSON error for `--json`, and produces no evidence or traceback. Accept
an ordinary command error (exit 1) or usage error (exit 2). Test both flag spellings
and text mode separately. Require a validation error naming `top_k` during SDK
construction. Test a negative value on a modified SDK query at the gate as a
separate control. Require no dispatch, database opening or model call there.
The direct caller check must match the rejection decisions. There is no speed
target or claim that the product outperforms callers already validating inputs.

Require the same successful baseline values and continued scope, owner, history
and lineage correctness. Veto any changed supported result, additional opening
on invalid widths, missing record or changed memory. Repeat the complete
comparison independently on the exact revision. A systematic contract failure
requires zero residual cases. Sampling intervals would misrepresent an exhaustive
fixture matrix. Use one CPU per run, 256 MiB RAM, 20 MiB scratch and five minutes
per panel. Measure no retrieval quality, service load or inference costs.

[sqlite]: https://www.sqlite.org/lang_select.html#the_limit_clause
[slice]: https://docs.python.org/3.12/library/stdtypes.html#common-sequence-operations
