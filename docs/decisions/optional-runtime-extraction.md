# Keep the memory substrate independent of the optional runtime

**Status: proposed extraction and compatibility contract, not an implemented split.**
Baseline: main `f80e96321026933ad29696d715edd7d97434b6fd`, 24 December 2026.
This decision complements the [architecture](../ARCHITECTURE.md) and
[explicit task execution contract](explicit-task-execution.md). It does not remove any
feature, establish a new service, or change an existing command, permission or data format.

## Decision

Morgan owns memory, including scoped evidence, revisions, retrieval, ingestion, model-backed
memory transformations, and resource-specific access checks. Memory artifacts, checkpoints
and handoffs describe evidence or proposed work, not permission or proof of an external action.

A future independent control plane owns declarative environment and policy revisions, plans
and explicit approval of access changes. The runner owns finite execution and receipts.
These are separate roles: a policy/profile registry should not run handlers or supervise
model processes, and a memory store should not grant execution authority. The optional local
personal agent remains useful as a reference client, not a prerequisite for Morgan.

## Inventory at the baseline

A static inventory of `git ls-tree -r` and physical Python lines (including comments and blank
lines) under `morgan_brain/` gives 121 files and 27,407 lines. Thirty optional runtime,
owner and planning modules account for 6,677 lines (24.4%). This is a candidate ownership
boundary, not a deletion estimate, security score or measured performance improvement.
Forty test filenames match legacy-feature keywords; that is not an executed test count.

| Responsibility | Module groups | Proposed disposition |
| --- | --- | --- |
| Memory data plane | `memory/`, `composition.py`, `models.py`, memory-specific `providers/` | Keep; improve evidence, retrieval and consolidation. |
| Team memory | `surfaces/team_*`, `team_*`, `slack_team.py` | Keep resource enforcement and memory-specific adapters. |
| Memory clients | `surfaces/cli/`, `surfaces/mcp_server.py`, `app/` | Keep memory operations; isolate optional planning/review commands and one-turn chat client as appropriate. |
| Explicit task execution and reconciliation | `tasks.py`, `task_batches.py`, `task_receipts.py` | Extract first to an independent runner library. |
| Finite local delivery and worker lifecycle | `local_notes*.py`, `local_recurrence.py`, `local_worker_state.py`, `local_supervisor.py`, `launch_agent_plan.py` | Extract to optional local runner adapter. |
| Local inference process ownership | `model_cycle.py`, `model_guardian.py`, `runtime_check.py`, `owner_loop.py`, `owner_model.py` | Extract to optional runtime adapter. Keep volatile model API calls for memory in Morgan. |
| Personal planning and reviewed UI | `availability.py`, `daily_brief*.py`, `guided_*.py`, `owner_input.py`, `owner_search.py`, `owner_ui.py`, `owner_loop_plan.py`, `native_dialog.py`, `note_proposal_cli.py` | Extract to reference client; preserve source IDs and serialized formats. |
| Explicit notification effects | `owner_push*.py`, `local_alert*.py` | Extract to runner notification adapters. |
| Old paths after parity | Existing import and command facades | Deprecate only with supported replacement, migration guide and announced compatibility period. |

AST inspection counted 27 distinct importing-file/imported-module pairs from the
optional group to core, four to client surfaces, and three client-to-optional pairs:
`surfaces/cli/commands.py` imports `daily_brief`; `surfaces/cli/proposal_review.py`
imports `daily_brief` and `local_notes`. No direct team-to-optional imports were seen.
These counts use path-prefix groupings, not a full dynamic call graph. This PR adds
a direct static import guard for the memory core and team, including relative imports.
It is an architecture regression check, not a sandbox or a security certificate.

## Extraction increments and acceptance

1. **Pin public contracts.** Record supported imports, CLI inputs/output/exit status,
   JSON and MCP contracts, journal version, source identities and receipt bindings.
   Use synthetic fixtures, not personal workspaces.
2. **Split explicit runner primitives.** Isolate the small shared transaction-helper
   dependency without changing its semantics. Preserve exact identity and attempt state,
   approval expiration, refusal on conflict, cancellation and receipt reconciliation.
   A start without a confirmed result remains outcome-unknown, never an automatic retry.
3. **Move local worker and provider lifecycle with compatibility facades.** Preserve
   finite limits, STOP, restart and independent process cleanup. No service installation
   or automatic launch. A missing optional dependency reports that fact.
4. **Extract the reference owner app and notifications.** Route memory operations
   through Morgan's documented SDK or CLI rather than opening its databases. Keep
   private workspace and delivery semantics. Reviewed text is not a grant.
5. **Offer an opt-in migration.** Operator verifies backup and stops the old worker.
   Verify journal format and state read-only before changing ownership. Keep one writer;
   preserve request/attempt IDs, receipts, pending/running/completed/cancelled/unknown
   states and existing scope. Reconcile uncertain external effects with the provider;
   never create a replacement delivery by default. Rollback must not duplicate an action,
   reset actual permissions or restore a stale execution journal.
6. **Validate both installations.** A fresh core-only build exercises SDK, CLI/MCP,
   provenance, reload and backup/restore; a runner/reference-client installation exercises
   old and new entry points and fixture parity, interruption, restart, STOP and refusal.
   Compare wheel dependencies/size and latency in pin-matched environments. Test each
   supported operating system and report skips. No deletion or major-version retirement
   until an independent review and the replacement/migration tests pass.
7. **Integrate the control plane independently.** Start with a dry-run plan and two
   synthetic least-privilege profiles, no real changes of access. It may describe intended
   resource access and pin a configuration revision, but the resource enforces its current
   grants. A pinned profile or cached catalog is not authority; configuration rollback
   cannot resurrect revoked grants. Morgan's team reload governs subsequent requests;
   in-flight requests can finish on their starting configuration. Validate actual
   supported revocation boundaries rather than claiming cancellation of all in-flight work.

No core command is removed in this change; the runtime and reference client packages
above are proposed, not created. The control plane must not become a required dependency
of either Morgan or the standalone runner.

## Evidence and scope of measurement

- [Earlier scale check](../measurements/2026-12-morgan-end-to-end-scale.md): 512 Git sections,
  1,025 notes, eight client workers, 64 correct citations; only seven used hybrid ranking
  while 57 used lexical fallback. Recall p95 was 187.41 ms in the first run and 129.04 ms
  in a recheck; these are not production SLOs or full hybrid throughput. In the separate
  synthetic core test of 10,001 notes, 30 evidence calls had 2.33 ms median on recheck.
- [Bilingual notes](../measurements/2026-12-23-team-notes-bilingual.md): 40 synthetic notes,
  76 questions, 18/24 cross-language answers in the top five with 512-token embeddings,
  zero cross-language answers ranked first under fusion; all eight unanswerable questions
  returned candidates. Improve memory's retrieval, not permissions inferred from ranking.
- [Owner loop probe](../measurements/2026-11-06-finite-owner-loop.md): one unapproved draft
  took 24.330 seconds; idle SIGTERM 0.044 seconds, STOP on a second process 0.118 seconds.
  One historical macOS run, not production service endurance or proof of delivery.
- [Task recovery](../measurements/2026-11-task-recovery.md): earlier process-exit checkpoint
  tests distinguish durable memory from external effects. A checkpoint is never an execution
  receipt. Preserve existing opt-in behaviors through extraction, not a new auto-run loop.

Design references: [declarative agent environments](https://t.me/llm_under_hood/1027),
[NixOS configuration](https://nixos.org/manual/nixos/stable/#sec-changing-config),
[OpenGitOps](https://opengitops.dev/), [OPA](https://www.openpolicyagent.org/docs/),
[METR's December 2026 assessment](https://metr.org/blog/2026-12-22-anthropic-control-assessment/).
The first is a practitioner's description; the assessment studied another system.
These references motivate versioned configuration and independent enforcement;
neither constitutes evidence that Morgan or a proposed runner is production-secure.

[LongMemEval V2](https://arxiv.org/abs/2605.12493),
[Hindsight](https://aclanthology.org/2026.acl-demo.27/),
[Zep](https://arxiv.org/abs/2501.13956) and [MemGPT](https://arxiv.org/abs/2310.08560)
motivate long-history evaluation, typed observations, temporal evidence and budgeted
working context. They do not justify importing a general executor into a memory store.
Record retrieval and downstream task success, cost and latency separately under the
same dataset and budget; do not transfer results between incompatible systems.

Full dynamic dependency analysis, new package migration and production acceptance remain
future work. This decision and its static guard do not validate real provider behavior.
