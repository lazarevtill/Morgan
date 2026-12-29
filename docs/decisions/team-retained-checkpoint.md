# Retained team withdrawal checkpoints, not serving authority

**Status:** private, bounded operator primitive, not enabled in the team service.
This slice implements the retained intent/checkpoint portion of the
[withdrawal acceptance design](team-withdrawal-authority-acceptance.md). It
does not append decisions to an authority journal, verify journal contents,
verify source previews, perform withdrawal, or grant disclosure. There is no
CLI, endpoint, provider, configuration or ordinary memory integration.

## Contract and trust

An operator can provision a new private POSIX directory and explicitly
enroll each immutable deployment/space identity with a scope-bound generation
zero observation. Ordinary opening refuses missing or malformed state and
never reconstructs it from content. An existing or retired incarnation cannot
be enrolled again in that registry. Even an already completed receipt must
match its entire intent, including the source declaration and separate content
digests, prior and prospective next anchor, record identity and scope.

The operator must establish the directory on an independently retained and
protected storage domain outside both content and authority-journal backups.
This code cannot establish that physical separation, prevent provisioning a
different directory after losing the trusted one, detect an owner restoring
both journal and its retained checkpoint, or authenticate an operator.
Do not use it to operate a protected deployment without the independent
retention and enrollment-lifecycle mechanism required by the acceptance design.

A `JournalObservation` is a typed assertion from a trusted, separate journal
verifier, not a signature or proof by itself. The caller must verify the actual
journal, its scope, predecessor, exact reviewed intent and next digest. Binding
the observation to a scope rejects accidentally supplying another space's
anchor even when the generation and digest are equal. The prototype does not
define the future journal encoding or compute its next digest.

## Durable steps

1. Call `prepare(intent, observed=prior)` only after operator review and
   verified source and journal observations. It retains an exact pending
   intent, and refuses a new intent if the scope already has a pending
   operation or the journal observation differs from the current checkpoint.
2. The separate authority journal commits the exact reviewed append. This
   implementation has no authority journal and cannot perform that append.
3. Call `advance(intent, observed=next)` with the exact independently verified
   resulting journal anchor. The retained checkpoint changes only from the
   pending intent's predecessor to its specified next generation.
4. Call `acknowledge(intent, observed=next)` after revalidating the journal
   and retained state. This durably records a completed receipt and clears
   pending. It does not allow a serving process to resume.
5. `verify(scope, observed=current)` compares a trusted observation against
   the current retained checkpoint and refuses pending, retired, unknown or
   mismatched scope. It is a point-in-time check, not a service or transport
   lease. `inspect` only returns private retained metadata for recovery.

Retries of the same exact receipt reconcile its own phase; a completed receipt
can reconcile only against the current observed checkpoint with no pending
operation, never roll it back. An uncertain prepared intent stays pending
until operator recovery; there is no API to silently abandon it or to reopen
serving. A retired scope retains its history.

If enrollment fails after the registry replacement but before its directory
flush, the new incarnation may already be visible. Do not retry enrollment:
an existing incarnation must still refuse a second enrollment. Independently
reverify the matching journal's scope and genesis anchor, then call
`verify(scope, observed=genesis_observation)` to re-establish the directory
flush boundary. If the exact enrollment is absent, retired, pending or disagrees
with that observation, stop for operator reconciliation instead of inferring
or recreating a genesis.

The implementation uses one canonical JSON registry with a persistent private
nonblocking exclusive file lock, checked regular-file and directory identities,
bounded read, and write-to-private-temporary-file, file flush, atomic replace
and directory flush. Provisioning also flushes its parent directory. Repeated
successful reconciliation flushes the directory again if the original caller
might have lost the acknowledgement after replace. A process crash can leave
an unused temporary file; it is not interpreted as state and no automatic
cleanup runs. The local filesystem owner and cooperative lock protocol are
trusted. No power-loss, filesystem-specific, or remote retention guarantee
is established by the process tests.

Limits are 1 MiB of canonical registry bytes, 128 enrolled incarnations and
512 retained completed or pending receipts across the deployment. Full
validation precedes any new write; malformed, duplicated, over-limit and
foreign state refuses. No history is truncated when the limit is reached.
An operator must select and test a migration/retention strategy before a
larger deployment. Private receipt IDs, source IDs and digests remain metadata
that must not be logged or exposed to ordinary callers.

## Evidence

```sh
python -m pytest -q tests/unit/test_team_withdrawal_checkpoint.py
```

The synthetic tests cover independent per-scope state, exact receipt replay,
missing and retired scope refusal, same-anchor foreign observations, bounded
malformed data, duplicate keys, symlink and FIFO refusal, process-level lock
contention, and crashes immediately before/after atomic replace at all three
phases. A synthetic directory-flush error prevents success even if the
replacement is visible; an exact retry re-establishes durability. The enrollment
flush-failure test separately verifies duplicate refusal and recovery through
the exact genesis observation. Old journal
against current checkpoint and older checkpoint against current journal refuse;
joint rollback of both is explicitly outside the guarantee. No actual journal
or content database, agent, model, service or private data participates.

The next gates remain the selected and provisioned independent retention
service, real journal verification and commit/recovery orchestration,
authoritative dependency index, full pre-ranking/serving/publication policy,
and shared admission, stop/drain and restore interlocks. Do not describe the
primitive as enforced withdrawal, an operator authority proof, or client
permission.
