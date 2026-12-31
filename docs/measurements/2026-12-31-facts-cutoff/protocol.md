# List facts at a requested effective time

CLI and MCP maintainers can use this protocol to test historical fact listings on
`cc91292269b1dabc168dab2a748d94d210746565`. The [gate](../../../morgan_brain/memory/gate.py)
already evaluates validity and supporting source revisions at one instant. On this revision
the CLI parser rejects a cutoff. The MCP tool does not advertise it and the installed SDK
can silently discard the extra argument. Direct Python callers can already use the gate.
[Recall and evidence](../../REVISION_CLIENT.md) require matching terms or known IDs.

## Candidate and controls

Adapters should accept the same timezone-aware cutoff as recall, validate it before opening
storage, forward it once and label the answer. Do not change eligibility, storage, revision
or clock behavior. Show the time on empty results too. Effective history includes later
corrections and backfills. It cannot reconstruct what the system knew on a past date.

Test both surfaces against direct gate results and hand labels. Use synthetic SQLite stores
with two owners and two or more projects sharing subjects, support events, an explicit
replacement, an independent support revision and intrinsic and unsupported controls.
Use one microsecond before, at and after a boundary, plus an equivalent offset.
Exercise empty results, subject selection, default project, explicit all-projects and
bounded MCP output with remaining counts. Retain a control with no cutoff.

## Acceptance and resources

Reviewers should reject any wrong ID, stale support, foreign record, extra model call,
new storage operation or change to the implicit output. Every valid request must match
the existing projection at that instant, including the MCP limit, and every supplied
time must be visible. Reject blank, malformed, naive and overlong inputs before opening
storage. Require 100% because each expected set is deterministic. No population inference
or latency claim follows.

An independent validator froze additional fork and merge cases with a second insertion order
before implementation. The fixture has SHA-256
`d4465cbc70dd4b67e9c59b87d0a1a7ecfb0b644c65675e9e3f62697a87402e89`.
Require every explicit case, refusal and implicit control to pass on both surfaces.
Measure database opens and gate calls, and count failed requests separately from wrong
answers. Use Python 3.12, MCP 1.30.0, SQLite 3.45.1 on Ubuntu WSL2. Keep each verification
under five minutes on one CPU with temporary directories and embeddings disabled.
