# Shared memory in agent teams: evidence and next checks

As of 24 December 2026. Morgan is a memory substrate, not an agent scheduler. This review
turns external research into testable requirements, not claims that Morgan beats other
systems. The first acceptance scenarios are executed in the
[measurement record](../measurements/2026-12-team-shared-memory-acceptance.md).

## Evidence and limits

The [December swarm survey](https://awesome-agent-swarms.ai/) is a useful, selective
review: 337 catalogue records from November, 329 distinct primary-source links,
39 December sources (38 new and one revised work), and 122 coded comparison units in the
December evidence matrix.
These are not independent studies or additive sample counts.
The [method](https://github.com/ouroboros-agent/awesome-agent-swarms/blob/main/updates/2026-12-22/METHOD.md)
and report explicitly distinguish matched controls, published reports and observations.
It is not a preregistered systematic review, and its authors did not rerun the experiments.

| Mechanism | Relevant primary evidence | Consequence for Morgan |
| --- | --- | --- |
| Scale and economics | [PACE v2](https://arxiv.org/abs/2611.17610v2) compares stronger baselines; [What Do Additional Agents Buy?](https://arxiv.org/abs/2612.28759v1) controls for workflow. | Report actual tokens, tool calls, time and task outcome separately. |
| Fresh context | [Paradigm 3](https://www.paradigm3.org/research/swarms) compares one long context, teams and consecutive fresh sessions at a matched resource ceiling. | Compare a restarted single reader with the same files and evidence before claiming team gains. |
| Memory substrate | [ScaleMAS v1, Table 2](https://arxiv.org/html/2610.16120v1) reports 55.1%, 46.8%, 38.0% on BrowseComp-Plus with four agents, shared, private and no store respectively. | Scope and cap each read; measure the entire read budget, not only top-k. |
| Context boundaries | [COLLABMEM](https://aclanthology.org/2026.emnlp-main.1194/) and [CoMemBench](https://arxiv.org/abs/2609.32192) distinguish access, routing, provenance, conflict, retention and verified handoffs. | Check intended context and evidence, not only API success or retrieval scores. |
| Correlated evidence | [Correlated Promotion Benchmark](https://arxiv.org/abs/2609.30813) and [More Agents, More Echo](https://arxiv.org/abs/2612.24280v1) find repeated claims can obscure independently sourced evidence. | Preserve exact derivations and different source records; do not mistake citation popularity for verification. |
| Governance | [Anthropic governance study](https://www.anthropic.com/research/multi-agent-governance) finds ambiguous ownership can duplicate work or leave it undone. | Ownership and side-effect control belong to an authorized workflow layer, not to remembered text. |
| Organization and consensus | [SMAT v1](https://arxiv.org/abs/2612.34628v1) reports selected task-specific improvements; [Full Visibility](https://arxiv.org/abs/2612.10221v1) reports early convergence under broad sharing. | Preserve independent branches and apply explicit review; no universal topology or model-mixture claim. |

In particular, a record's identity and declared origin are not evidence that the claim is true,
independently obtained or human-approved. The same text can occur in different original records;
different summaries can derive from one original. These distinctions matter more than raw counts.

## Implemented boundary and measured gaps

Morgan already provides explicit scopes, grants checked per request, stable deliveries, immutable
revisions, exact evidence, and structured artifacts with bounded transitive source inspection.
The new acceptance checks exercise the real team HTTP surface and its storage without an LLM.

- An entitled multi-space caller selects A, B, A with the identical query and verifies the
  exact current record in each space. An unset space must not become global recall. Selection
  of the user's intended space remains a caller responsibility.
- Typed summaries preserve their declared source roots; a correction to an original remains
  visible in a descendant's lineage after restart. A current direct reference alone is not
  enough to establish current transitive evidence.
- Concurrent writers and repeated delivery IDs preserve records and recall after a process
  restart. Concurrent rival corrections remain conflicted until explicitly reconciled.
- A separate shared reference is explicitly read and is read-only for the normal reader.

No runtime defect was reproduced by these acceptance cases. They add regression coverage
rather than invent a new subsystem. See [team artifacts](../TEAM_ARTIFACTS.md) for the
distinction between search candidates and exact current evidence.

## Next experiment (not executed)

Use one approved workflow with independently scored, pre-frozen expected outputs and source
identities. Keep the same eligible evidence set, task inputs, model version, aggregate per-task
token/tool budgets across all agents, deadline, output format and scoring rule. Compare:

| Agent count | Plain pinned Git/files and explicit handoff | Morgan scoped memory |
| --- | --- | --- |
| One | Fresh sequential contexts, retaining files | Fresh sequential contexts, retaining equivalent evidence |
| Two | Same initial evidence partition, same handoff opportunity | Same partition, same handoff opportunity |

Add a long single-context control if it answers a separate question. Track actual spend including
cached context, retrieval/embedding cost, retries, elapsed time, correct next action with exact
source and current version, and unnecessary repetition. Distinguish correct output, task completion
and a source hit. Measure wrong authorized context separately from an access denial. Treat a
documented conflict without decisive evidence as a request for confirmation rather than a vote.

Use an ordinary workflow and a same-origin repeated-summary case with a separate primary record;
include a conflict with no decisive evidence. Freeze cases and scoring before running. Report
each attempted case and failure, with paired counts rather than a general superiority claim.
Do not interpret a wider shared retrieval result as authorization to expose another space.

## External benchmark availability

- [COLLABMEM paper](https://aclanthology.org/2026.emnlp-main.1194/) evaluates 1,118 core probes
  and 3,359 scaled probes. The paper promises code and data, but a released scored dataset was
  not verified here.
- [CoMemBench v1 public release](https://huggingface.co/datasets/anonymous-submission-333/anonymous-submission)
  contains 800 workflows and 800 paired variants. The annotations are CC BY 4.0; upstream
  assets have separate terms. The dataset card explicitly withholds scoring oracles and
  certified execution environments. Do not claim a full benchmark score from public task
  metadata; a restricted public metadata/handoff study is a different experiment.
- [CPB source release](https://github.com/lxy1134/iclr_2027) lists MIT code and authored
  scenarios. Static third-party texts have incompatible source licences and are distributed as
  a recipe. Original run outputs are not all published. A new evaluation must use the
  exact released revision and check rights for each source; it is not a rerun by assertion.

The [measurement record](../measurements/2026-12-team-shared-memory-acceptance.md) also
contains a reproducible metadata-only CoMemBench study on the pinned public annotations. It
checks all 800 graph families and 8,975 corresponding context references and uses declared
partition identifiers from 20 retrieval families in model-free Morgan scope checks. Notably,
the v16-labeled standalone topology descriptors'
counts differ from the actual published workflow graph counts; the study uses the graph and
context references, not the descriptors, as its source. The cause has not been established.

Official benchmark scoring is deferred until data and scoring are available under suitable
terms. No external benchmark code or large execution environments are installed.
