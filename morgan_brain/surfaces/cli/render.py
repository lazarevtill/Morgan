"""The human-readable form of each payload.

Output only. Every function here takes the dictionary ``payloads`` built and returns a
string; none of them reach for a store, a setting or a model.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any


def _render_remember(data: dict[str, Any]) -> str:
    return f"Stored memory {data['id']} in project {data['project']!r}."


#: Why an empty recall is empty, in words: the owner acts differently on each.
_ABSTAINED = {
    "empty": "empty",
    "declined": "declined: nothing stood out above the background",
}


def _revision_note(record: dict[str, Any]) -> str:
    notes = []
    if record.get("revision_state") in ("inactive", "conflicted"):
        notes.append("revision=" + record["revision_state"])
    if record.get("support_state") in ("unsupported", "inactive_support", "conflicted_support"):
        notes.append("support=" + record["support_state"])
    if record.get("revision_state") == "conflicted" or record.get("revision_truncated"):
        notes.append("eligible=" + ",".join(record.get("eligible_leaf_ids", [])))
        if record.get("revision_truncated"):
            notes.append(
                f"showing {len(record.get('eligible_leaf_ids', []))} "
                f"of {record['eligible_leaf_count']}"
            )
    return " (" + "; ".join(notes) + ")" if notes else ""


def _render_recall(data: dict[str, Any]) -> str:
    if not data["results"]:
        scope = "any project" if data["all_projects"] else f"project {data['project']!r}"
        why = _ABSTAINED.get(data["reason"])
        return f"No memories found in {scope} ({why})." if why else f"No memories found in {scope}."
    return "\n".join(
        f"{i + 1}. [{r['kind']}/{r['project']}] {r['content']}{_revision_note(r)}"
        for i, r in enumerate(data["results"])
    )


def _render_facts(data: dict[str, Any]) -> str:
    cutoff = data.get("effective_at")
    if not data["facts"]:
        label = f"facts valid at {cutoff}" if cutoff else "currently-valid facts"
        return f"No {label} (project={data['project']!r}, all_projects={data['all_projects']})."
    header = f"Facts valid at {cutoff}\n" if cutoff else ""
    return header + "\n".join(
        f"{f['subject']} {f['predicate']} {f['object']} (confidence={f['confidence']:.2f}, "
        f"project={f['project']}){_revision_note(f)}"
        for f in data["facts"]
    )


def _render_forget(data: dict[str, Any]) -> str:
    scope = "all projects" if data["all_projects"] else f"project {data['project']!r}"
    lines = [
        f"Forgot {scope}: memories={data['memories']} facts={data['facts']} "
        f"history={data['history']}",
        f"Snapshot (undo with `morgan restore`): {data['snapshot']}",
    ]
    lines.extend(f"WARNING: {w}" for w in data["warnings"])
    return "\n".join(lines)


def _render_consolidate(data: dict[str, Any]) -> str:
    lines = []
    for project, ops in data["applied"].items():
        lines.append(f"{project}: {len(ops)} fact operation(s)")
        lines.extend(
            f"  {op['op']:<6} {op['subject']} {op['predicate']} {op['object']}" for op in ops
        )
    return "\n".join(lines) or "Nothing to consolidate."


def _render_ask(data: dict[str, Any]) -> str:
    answer = str(data["response"])
    if data.get("schema_version") == "morgan.answer.v1":
        if data["abstained"]:
            return answer + "\nAbstained: insufficient evidence."
        return (
            "Unverified model answer: citations identify sources, not proof of this conclusion.\n"
            + answer
            + "\nEvidence IDs: "
            + ", ".join(data["evidence_ids"])
        )
    return answer


def _render_row_counts(rows: dict[str, Any], totals: dict[str, Any] | None) -> list[str]:
    """The scoped row counts, each beside its total -- what told the owner on 2026-09-21 that
    a project-scoped zero was not the whole database. ``memories: 3 in project 'personal' (5
    across all projects)``; under ``--all-projects`` the scope and the total are the same
    number, so only one is shown.
    """
    scope = rows["scope"]
    lines = []
    for key in ("memories", "fts", "vectors"):
        value = rows[key]
        if scope == "all projects":
            lines.append(f"{key}: {value} across all projects")
        else:
            total = totals.get(key) if totals else None
            lines.append(f"{key}: {value} in {scope} ({total} across all projects)")
    return lines


def _render_probe(name: str, verdict: str, probe: dict[str, Any] | None) -> str:
    """``embedding_provider: slow (4.2 s; MORGAN_DOCTOR_SLOW_AFTER_SECONDS=2.0)`` -- the
    verdict, how long the answer took, and, when it is not plainly reachable, why."""
    if probe is None:
        return f"{name}: {verdict}"
    if verdict == "unreachable":
        return f"{name}: unreachable ({probe['error']})"
    parts = [f"{probe['seconds']:.1f} s"]
    # Named only when the clock is why it is slow: a 503 answered at once is slow for what it
    # said, and its status follows.
    if verdict == "slow" and probe["seconds"] > probe["slow_after_seconds"]:
        parts.append(f"MORGAN_DOCTOR_SLOW_AFTER_SECONDS={probe['slow_after_seconds']}")
    if probe["error"]:
        parts.append(str(probe["error"]))
    return f"{name}: {verdict} ({'; '.join(parts)})"


def _render_data_flow(flow: dict[str, Any]) -> str:
    what = "; ".join(f"{command}: {text}" for command, text in flow["carries"].items())
    return f"data_flow: {flow['host']} ({', '.join(flow['settings'])}) receives {what}"


def _render_migration(migration: dict[str, Any] | None, reason: str | None) -> str:
    if migration is None:
        return f"migration: {reason}"
    head = f"migration: user_version {migration['user_version']} of {migration['code_version']}"
    if not migration["pending"]:
        return f"{head}, nothing pending"
    steps = ", ".join(_step_line(s) for s in migration["pending"])
    return f"{head}; pending: {steps} -- `morgan migrate` runs them, doctor runs none"


def _render_snapshots(snapshots: dict[str, Any]) -> str:
    if not snapshots["count"]:
        return f"snapshots: none in {snapshots['dir']}"
    return (
        f"snapshots: {snapshots['count']} in {snapshots['dir']}, newest {snapshots['newest']}, "
        f"{snapshots['bytes']} bytes in all"
    )


def _render_project(project: dict[str, Any]) -> str:
    capture = "on" if project["capture_enabled"] else "off"
    if project["paused_until"]:
        capture += f", paused until {project['paused_until']}"
    if project["retention_days"] is not None:
        capture += f", kept {project['retention_days']} days"
    consolidate = "on" if project["consolidate_enabled"] else "off"
    return (
        f"project {project['name']!r}: {project['classification']}, capture {capture}, "
        f"consolidate {consolidate}"
    )


def _fmt_cosine(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _render_vector_audit(value: dict[str, Any]) -> str:
    """``doctor --vectors``'s report: the pooled numbers, then each client's own, then any id
    the clients disagreed on, then the note about Ollama serialising concurrent clients."""
    lines = [
        f"vector_audit: {value['sampled']} sampled, min {_fmt_cosine(value['min'])}, "
        f"median {_fmt_cosine(value['median'])}, {len(value['below_tolerance'])} below "
        "tolerance"
        + (f" ({', '.join(value['below_tolerance'])})" if value["below_tolerance"] else "")
    ]
    for label, stats in value["per_client"].items():
        if stats.get("error"):
            lines.append(f"  {label}: error ({stats['error']}), {stats['wall_seconds']:.3f} s")
            continue
        lines.append(
            f"  {label}: min {_fmt_cosine(stats['min'])}, median {_fmt_cosine(stats['median'])}, "
            f"{len(stats['below_tolerance'])} below tolerance, {stats['wall_seconds']:.3f} s"
        )
    if value["disagreements"]:
        lines.append(f"  disagreements between clients: {', '.join(value['disagreements'])}")
    lines.append(f"  {value['note']}")
    return "\n".join(lines)


def _render_doctor_line(key: str, value: Any, data: dict[str, Any]) -> list[str]:
    """The lines one key of doctor's report prints as. A key whose value another key's line
    already carries prints none."""
    if key == "vectors_missing":
        return [f"vectors_missing: {value} (run `morgan reembed` to add them)"] if value else []
    if key in (
        "database_error",
        "embedding_dim_error",
        "rows_all_projects",
        "provider_probe",
        "embedding_probe",
        "embedding_space_reason",
        "migration_reason",
        "projects_reason",
        "vector_audit_reason",
    ):
        return []  # folded into the line of the key it describes
    if key == "database":
        error = data.get("database_error")
        if error is None:
            return [f"database: {value}"]
        missing = error.startswith("no database yet")
        return [f"database: {value} ({'no database yet' if missing else error})"]
    if key == "embedding_dim":
        error = data.get("embedding_dim_error")
        return [f"embedding_dim: {value}" if error is None else f"embedding_dim: {value} ({error})"]
    if key == "env_files":
        return [f"env_file: {f['path']} ({'present' if f['present'] else 'absent'})" for f in value]
    if key == "data_flow":
        return [_render_data_flow(flow) for flow in value]
    if key in ("provider", "embedding_provider"):
        probe_key = "provider_probe" if key == "provider" else "embedding_probe"
        return [_render_probe(key, value, data.get(probe_key))]
    return _render_doctor_detail(key, value, data)


def _render_doctor_detail(key: str, value: Any, data: dict[str, Any]) -> list[str]:
    if key == "embedding_space":
        if value is None:
            return [f"embedding_space: none ({data.get('embedding_space_reason')})"]
        return [
            f"embedding_space: {value['id']} ({value['model']}, {value['dims']} dims): "
            f"fingerprint {value['fingerprint']}; strings sha256 {value['strings_digest']}"
        ]
    if key == "migration":
        return [_render_migration(value, data.get("migration_reason"))]
    if key == "vector_audit":
        if value is None:
            return [f"vector_audit: none ({data.get('vector_audit_reason')})"]
        return [_render_vector_audit(value)]
    if key == "snapshots" and value is not None:
        return [_render_snapshots(value)]
    if key == "rows" and value is not None:
        return _render_row_counts(value, data.get("rows_all_projects"))
    if key == "projects":
        if value is None:
            return [f"projects: none ({data.get('projects_reason')})"]
        return [_render_project(p) for p in value] or ["projects: none recorded yet"]
    if key == "code_roots":
        return [
            f"code_root: {r['path']}" + ("" if r["is_directory"] else " (not a directory)")
            for r in value
        ]
    return [f"{key}: {value}"]


def _render_doctor(data: dict[str, Any]) -> str:
    return "\n".join(line for k, v in data.items() for line in _render_doctor_line(k, v, data))


#: The human-readable form of each verb's payload. Rendering only -- which handler
#: produced the payload is the dispatcher's business, not this module's.
def _render_import(data: dict[str, Any]) -> str:
    return (
        f"Imported {data['memories']} memories from {data['conversations']} conversations "
        f"into {data['archive_project']!r}; {data['held_out']} conversations held out in "
        f"{data['holdout_project']!r}, {data['skipped_turns']} turns skipped. "
        f"{data.get('unresolved_user_turns', 0)} user turns have unverified authorship; "
        "they are not attributed to the owner."
    )


def _render_snapshot(data: dict[str, Any]) -> str:
    # "snapshots" is present only under --list -- the one discriminator between the two
    # shapes cmd_snapshot returns.
    if "snapshots" in data:
        if not data["snapshots"]:
            return "No snapshots yet."
        return "\n".join(
            f"{s['path']} ({s['bytes']} bytes, user_version={s['user_version']}, "
            f"counts={s['counts']})"
            for s in data["snapshots"]
        )
    return (
        f"Wrote {data['path']} ({data['bytes']} bytes, user_version={data['user_version']}, "
        f"counts={data['counts']})"
    )


def _render_restore(data: dict[str, Any]) -> str:
    return (
        f"Restored: before={data['before']} after={data['after']} "
        f"(the database as it was is saved at {data['safety_snapshot']})"
    )


def _render_reembed(data: dict[str, Any]) -> str:
    return (
        f"Embedded {data['embedded']} memories with {data['model']} ({data['dims']} dims); "
        f"{data['kept']} already had its vector. Snapshot first: {data['snapshot']}"
    )


def _step_line(step: dict[str, Any]) -> str:
    return f"{step['number']} {step['name']} ({'heavy' if step['heavy'] else 'light'})"


def _render_migrate(data: dict[str, Any]) -> str:
    # "steps" is present only once steps have run -- the one discriminator between the two
    # shapes cmd_migrate returns.
    if "steps" not in data:
        if not data["pending"]:
            return (
                f"Nothing to migrate: {data['database']} is at user_version "
                f"{data['user_version']}, and this morgan knows {data['code_version']} steps."
            )
        lines = [
            f"{data['database']} is at user_version {data['user_version']}; this morgan knows "
            f"{data['code_version']} steps. Pending:"
        ]
        lines.extend(f"  {_step_line(s)}" for s in data["pending"])
        if data["dry_run"]:
            lines.append("Dry run: nothing was changed.")
        return "\n".join(lines)
    lines = [f"Snapshot first: {data['snapshot']}"]
    for s in data["steps"]:
        counts = ", ".join(f"{table}={n}" for table, n in s["counts"].items())
        lines.append(f"  {_step_line(s)}: {counts or 'no rows counted'}")
    lines.append(
        f"user_version {data['from_version']} -> {data['user_version']}, quick_check "
        f"{data['quick_check']}; rows before={data['before']} after={data['after']}"
    )
    space = data.get("embedding_space")
    if space is not None:
        lines.append(_space_line(space))
    return "\n".join(lines)


def _space_line(space: dict[str, Any]) -> str:
    if space["fingerprint"] == "unverified":
        return f"space {space['id']} unverified; the first call will verify it ({space['reason']})"
    return (
        f"embedding space {space['id']} ({space['model']}, {space['dims']} dims): "
        f"fingerprint {space['fingerprint']}"
    )


def _render_inspect_context(data: dict[str, Any]) -> str:
    lines = [
        f"Continuation inspection: {data['project']} at {data['effective_at']}",
        "Coverage: requested IDs only; action authority: none.",
    ]
    for name, section in data["sections"].items():
        lines.append(f"{name}: {section['status']} (classification unverified)")
        for item in section["items"]:
            lines.append(f"  {item['quote']} [{item['event_id']}:{item['start']}:{item['end']}]")
            if item.get("verification"):
                lines.append("  Completion: unverified report.")
    for source in data["sources"]:
        lines.append(
            f"Source {source['id']} ({source['source']}, {source['author_id']}): "
            f"{source['content']}"
        )
    for item in data["withheld"]:
        lines.append(f"Withheld {item['event_id']} in {item['section']}: {item['reason']}")
    if data["missing_ids"]:
        lines.append("Missing IDs: " + ", ".join(data["missing_ids"]))
    return "\n".join(lines)


def _render_evidence(data: dict[str, Any]) -> str:
    header = f"Evidence in {data['project']} ({data['version']})"
    if (cutoff := data.get("effective_at")) is not None:
        header += f" effective_at={cutoff}"
    lines = [header]
    for item in data["results"]:
        line = f"[{item['id']}] {item['content']}{_revision_note(item)}"
        if item.get("kind") == "semantic":
            for key in ("valid_from", "valid_to"):
                if (value := item.get(key)) is not None:
                    line += f" {key}={value}"
            if (successor := item.get("superseded_by")) is not None:
                line += f" superseded_by={_review_quote(successor)}"
        lines.append(line)
    if data["missing_ids"]:
        lines.append("Missing IDs: " + ", ".join(data["missing_ids"]))
    return "\n".join(lines)


def _review_quote(value: str) -> str:
    """Keep readable Unicode while escaping controls and directional formatting characters."""
    encoded = json.dumps(value, ensure_ascii=False)
    return "".join(char if char.isprintable() else json.dumps(char)[1:-1] for char in encoded)


def _render_review(data: dict[str, Any]) -> str:
    """Show source context and the exact proposed claim before its confirmation digest."""
    if data["stored"]:
        return f"Stored reviewed commitment {_review_quote(data['id'])}. No execution authorized."
    review = data["review"]
    commitment = review["commitment"]
    lines = ["Review only: nothing stored.", "", "Original note (quoted lines):"]
    lines.extend(
        f"  {index}. {_review_quote(line)}"
        for index, line in enumerate(review["source_note"].splitlines(), 1)
    )
    lines.extend(
        [
            "",
            f"Selected proposal: {review['selection']}",
            f"Original line: {_review_quote(review['original_line'])}",
            f"Reviewed title: {_review_quote(commitment['title'])}",
            f"Due: {commitment['due']}; time: {commitment['minutes']} min; "
            f"priority: {commitment['priority']}; status: {commitment['status']}.",
            f"Owner: {_review_quote(review['owner'])}; "
            f"project: {_review_quote(review['project'])}.",
            f"Database: {_review_quote(review['database'])}",
            f"Reported author: {_review_quote(review['author_id'])}",
            f"Event: {_review_quote(review['event_id'])}; effective at: {review['effective_at']}.",
            "",
            "Only after reviewing these details, repeat with:",
            f"  --accept {data['review_sha256']}",
            "This confirms a user-stated commitment in memory, not permission to execute it.",
        ]
    )
    return "\n".join(lines)


RENDERERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "remember": _render_remember,
    "commitment": _render_remember,
    "review-proposal": _render_review,
    "recall": _render_recall,
    "facts": _render_facts,
    "evidence": _render_evidence,
    "inspect_context": _render_inspect_context,
    "forget": _render_forget,
    "ask": _render_ask,
    "consolidate": _render_consolidate,
    "doctor": _render_doctor,
    "import": _render_import,
    "snapshot": _render_snapshot,
    "restore": _render_restore,
    "migrate": _render_migrate,
    "reembed": _render_reembed,
}
