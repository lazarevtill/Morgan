# Can a never-effective assertion end an existing fact?

Memory maintainers can use this test to distinguish invalid new intervals from valid
cancellation records. At `9226100f5596468749b3f58f12690eca59c704ae`,
[closed history][history] requires positive duration. Apply the same admission rule when
the proposed end is in the future. Compare absolute instants after the write transaction
has resolved the actual start. A new assertion must have a moment at which it can be true.

## Controlled histories

Reproducers should exercise `MemoryGate.upsert_fact` against a new disposable SQLite
database for each case. Let T be the incoming writer's clock and S be T plus five
microseconds. Submit a finite assertion ending one microsecond before S, exactly at S
or one microsecond after S. Use the same key in another owner and another project.
Use a new target project in the first history only.

1. Give an explicit start S with no predecessor.
2. Give an explicit start S with a current predecessor.
3. Omit the start after an ordinary predecessor committed at S. The captured clock T is
   stale. Serialization must clamp the new start to S.
4. Repeat the implicit case after scheduling and cancelling a later successor. The
   predecessor now has a finite future end. The cancellation has an empty interval.

Development crosses these histories and ends with UTC, +05:30 and −07:00. Use T at
2026-01-10 12:00:00 UTC. Confirmation uses new IDs and T at 2028-02-29 23:59:59.999997
UTC. Reverse unrelated history order and rotate UTC, +05:45 and −03:30 across start,
end and clock. Keep all 36 cases per panel. An additional naive UTC unit control checks
legacy normalization.

## Baselines and decision

Reviewers should compare the unchanged gate and a caller-side check that the end is
later than the explicit start or the captured T. Test a transactional check only if the
baseline accepts a nonpositive interval. Select once on development, freeze the candidate
and independently rerun both panels. These are deterministic contract counts. Do not
apply population intervals or claim retrieval gains.

- Require refusal by `ValueError` for all 24 invalid submissions per panel, unchanged
  serialized database, caller object and scoped evidence, including after reopen.
  No new project, changed predecessor, false successor link or lost support is allowed.
- Require all 12 positive submissions per panel to persist exactly one microsecond,
  take effect at S, and expire at S plus one microsecond. Check expected predecessor
  closure and provenance. Unrelated scopes must remain unchanged.
- Retain read-only, identity, source and support checks, rejection of earlier scheduled
  heads, historical overlap and duration errors, disjoint backfills and explicit
  cancellation. Do not change existing row interpretation or open-ended writes.

One CPU per run, 120 seconds, 256 MiB RAM and 32 MiB temporary storage. No external
data, model or network is needed. A historical correction benchmark would require a
separate contract for source availability at the requested time.

[history]: ../../MEMORY_GUARANTEES.md#closed-historical-fact-imports
