# How should readers handle contradictory structured fields?

Maintainers can use these two independent experiments to test whether Morgan
can label a record as a valid strict answer or a complete team handoff
when its envelope leaves the meaning ambiguous. Both start at [main][main].
The [structured answer fix][answer] checks duplicate fields **inside** model
text. Here we test the enclosing response and a separate team artifact schema.

## Strict completion messages

Provider engineers should inspect the [strict contract][strict] and the
[Chat Completions reference][chat]. A refusal and a request to invoke a
function carry meaning even when an assistant message also supplies text.
The old function field still exists in the wire format. Morgan's optional
strict reader expects exactly one finished text response. It never executes
tools. The hypothesis is that checking only modern tool calls permits an
apparently valid answer or abstention to persist when a message also refuses
or asks for a function.

Use the current strict llama adapter with an HTTPX mock transport, real
count, generation and response validation, a deterministic fake embedder
and a separate local SQLite store per case. Include prior unrelated history.
Use a trusted episodic source or a fact with its trusted root, English or
Russian and a valid positive answer or a valid `UNKNOWN` abstention. Vary
identities, wording and key order on confirmation. Pin development seed
24019 and confirmation seed 58771. Use no live service, key or language
model. The fixture's usage fields exercise the counting contract only.

Cross each of the eight combinations with the following six messages.
Every message has matching model, usage, assistant role, valid strict
content and a stop finish. The baseline is the unchanged adapter. Compute
a rule that also blocks legacy calls from the paired outcomes as a logical
control. Do not describe that estimate as an executed adapter.

| Additional markers | Required outcome |
| --- | --- |
| None | Persist a valid turn |
| Null refusal, legacy call and tool list | Persist a valid turn |
| Empty tool list | Persist a valid turn |
| Nonempty refusal | Refuse before persistence |
| Legacy function call | Refuse before persistence |
| Modern tool call | Preserve refusal |

Require **48/48 per panel** with all 24 unsupported messages refused as
operational errors and all 24 supported completions unchanged. Check the
two memory events and both history entries for valid turns, exact citations,
abstention and usage. Compare database state across invalid turns. Do not
store an invalid generation as an ordinary abstention or retry it. Keep
the same template, count and generation call sequences and identical
limits, and omit provider content from diagnostics. Supplemental tests
should check a blank string, empty objects, malformed scalar markers and
the existing finish, role and content guards. Preserve absent, null or
empty-list tool calls, null or absent legacy calls and null, absent or
empty-string refusals. The protocol makes no claim about model semantics,
prompting or handling several simultaneous transport failures.

## Team handoff envelopes

SDK and team service maintainers can test [the artifact contract][artifact]
against [RFC 8259 section 4][rfc]. Repeated names can yield different
interpretations of the same bytes. A retained digest binds those bytes
but cannot settle which field a reader should use. Detect repeated decoded
names at every object depth in a prefixed artifact. Preserve acceptance of
valid alternate escaping, order and whitespace. Never infer source edges
from an unreadable typed record. Do not change stored text, note permissions,
provenance, external copies or a previously issued digest.

Use two deterministic sets of synthetic handoffs with exact record IDs,
source rows and independent namespace and cutoff. Use seeds 42043 and
91121. Cross direct root and transitive parent positions with four fields
(`source_ids`, `origin`, nested `owner` and nested `status`). For each use
repeated identical and conflicting values with literal or equivalent escaped
key spelling. Supply valid source alternatives for both interpretations.
Include a well-formed control in each field and position with varied order,
whitespace or escapes. Freeze **32 ambiguous and 8 valid cases** per panel.
Keep one unrelated plain-text control. Compare with current behavior and
measure how many valid cases byte equality with the canonical encoder would
reject. Interpret canonicalization as an offline diagnostic only.

Require all valid artifacts to retain full typed inspection, exact text
and source order, preview and bundle identities for the same observation.
Reject every ambiguous root on typed reads. For an ambiguous parent,
require rejection or mark the lineage incomplete and noncurrent. Report
that parent in `invalid_artifacts`. Keep the edge to the parent and infer no
edges beyond it. Report `direct_evidence_current` separately. It concerns
the activity of directly named IDs, including an active unreadable parent.
No successful new full export, full verification of an ambiguous retained
bundle or derived preview from such a bundle is acceptable. A standalone
previously delivered preview verifies its own bytes and selection only.
Include a separate local service fixture for publication, exact replay,
source correction, refusal before write and isolated spaces. Preserve
untyped historical evidence and explicitly record any replay behavior
change. Reject wrong grants, missing provenance or a partial write.

## Cost limits and controls

Performance reviewers should keep the correctness gates binding. The
strict rule adds only fixed message-field checks. Require unchanged
request counts, token limits, evidence and outputs on accepted calls.
For artifacts, compare whole successful preview calls on stable local
fixtures of 1, 5, 17 and 32 records. Include the largest supported direct
fanout, intermediate records for deeper lineages and valid equivalent
noncanonical input. Keep the original authorized snapshot sequence.
After eight warmups, measure 64 calls per size per process, eight fresh
alternating AB/BA process pairs. Record process CPU and elapsed p50, p95,
p99. Veto a median paired increase in block mean or block p95 CPU above
**both** 10% and 100 microseconds per preview on any size. Use nearest
rank and 10,000 paired block resamples with seed 301 for 95% intervals.
The absolute limit allows at most one added CPU second per 10,000 short
previews at that boundary. Report network-free timing separately from
team service correctness. No production latency estimates.

For each track freeze input manifests and code before running development.
Open only that track's confirmation after the baseline reproduces a mismatch
and its candidate meets all development gates. Run independent validation at
the exact head. Combine with the [preview][preview] and [answer][answer]
proposals in a separate checkout. Budget one CPU per operator, 512 MiB RAM,
50 MiB scratch and ten minutes per run. Serialize timing on cores 4 and 9
of one host. No GPU, model download, external provider, owner database,
untrusted code or live user credentials.

[main]: https://github.com/lazarevtill/Morgan/tree/d046439ec52519357627ae08ec51989b933b0056
[strict]: ../../decisions/strict-native-context.md
[chat]: https://developers.openai.com/api/reference/resources/chat/
[artifact]: ../../TEAM_ARTIFACTS.md
[rfc]: https://datatracker.ietf.org/doc/html/rfc8259#section-4
[answer]: https://github.com/lazarevtill/Morgan/pull/226
[preview]: https://github.com/lazarevtill/Morgan/pull/208
