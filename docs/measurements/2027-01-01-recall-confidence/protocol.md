# Does compact recall preserve zero confidence?

Agent adapter maintainers can use this control to distinguish a reported
confidence of zero from an absent value. [Fact metadata][guarantee] includes
confidence. It does not establish [truth or authority][reader]. The
[model][types] allows 0.0 through 1.0, while an episodic record can omit
confidence. The current [compact projection][projection] uses a truth test.

## Frozen cases and oracle

Run the same local, temporary database design at main
`9226100f5596468749b3f58f12690eca59c704ae` and the isolated change.
Use WSL, Python 3.12.3, the installed MCP SDK, keyword-only storage, explicit
IDs and UTC timestamps. Seed through MemoryGate and close before reading.
No models, user settings, real records or network calls. Allow one CPU,
256 MiB and 60 seconds per arm per panel.

Cross two projects with two fact sources, a direct user statement and an
inference backed by an active source. For every combination, retrieve one
fact each at confidence 0.0, 0.125, 0.5 and 1.0, plus an episodic result
with no confidence. Include a foreign owner and duplicate query terms across
projects. Use explicit time and scope. Development uses owner `cedar`,
confirmation uses `birch` and disjoint terms and IDs. Add a historical
zero predecessor and positive successor on confirmation, with results at
800 and 801 characters. Preserve eligibility on each side of the boundary.
Do not open confirmation until development passes.

Compare the exact ID and numeric value in the fixture with current facts,
full evidence and the CLI JSON payload. Check direct MCP dispatch, SDK text
decoded as JSON and structured content. A dictionary response schema alone
cannot establish field presence. Inspect size changes separately, retaining
the unmodified token and byte results of the [whitespace study][prior].

## Acceptance and stopping rules

Reviewers should require the omission to reproduce on main and perfect
fidelity on both splits on two independent runs. Zero must be present
as a number, never a boolean. Unset confidence must remain absent from
compact results. No change to other keys, provenance, support, conflict
metadata, output order, truncation, scope, discovery or error behavior is
allowed. Reject any extra write or nonzero change. Only an added confidence
key on a zero result may differ. Verify the text-formatting change in #198
separately against its own baseline. Preserve coverage of the inactive-source
and conflict cases in the regression suite.

These are deterministic contract cases. Report counts, exceptions and payload
cost without treating repeated projections as independent statistical samples.

[guarantee]: ../../MEMORY_GUARANTEES.md
[reader]: ../../decisions/reader-response-contract.md
[types]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/morgan_brain/models.py
[projection]: https://github.com/lazarevtill/Morgan/blob/9226100f5596468749b3f58f12690eca59c704ae/morgan_brain/surfaces/cli/payloads.py
[prior]: https://github.com/lazarevtill/Morgan/pull/199
