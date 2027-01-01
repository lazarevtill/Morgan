"""Frozen synthetic handbook development cases. None of the text is from a real ADR."""

import random

KINDS = ("link", "body", "heading", "path", "moved", "crowd")


def families():
    rng = random.Random(43711)  # noqa: S311 - fixed panel
    numbers = iter(rng.sample(range(11000, 20000), 48))
    result = []
    for kind in KINDS:
        for i in range(8):
            number = next(numbers)
            key = f"ADR-{number}"
            owner = f"policy/rule{i}.md" if kind != "moved" else f"relocated/storage{i}.md"
            text = (
                f"---\ndecision: {key}\nstatus: superseded\neffective: 2019-04-01\n---\n"
                f"# Retention plan {i}\nKeep the export for {30 + i} days. "
                + (f"Apply {key} to archives. " if i >= 4 else "")
                + "Review with operations. " * (i + 1)
                + "\n"
            )
            successor = (
                f"---\ndecision: REP-{number}\nstatus: accepted\neffective: 2021-05-20\n"
                f"supersedes: {key}\n---\n# Rotation\n"
                f"Discard temporary exports after {i + 1} days.\n"
            )
            files = [(owner, text), ("next/rotation.md", successor)]
            if kind == "body":
                files.append(("report.md", "# References\n" + f"See {key}. " * (3 + i) + "\n"))
            elif kind == "heading":
                files.append(("checklist.md", f"# {key}\nNotes.\n"))
            elif kind == "path":
                files.append((f"references/{key}.md", "# References\nNotes.\n"))
            elif kind == "moved":
                files.append((f"policy/{key}.md", f"# Moved\nSee {key} in the new folder.\n"))
            elif kind == "crowd":
                files.append(
                    ("links.md", "".join(f"# Link {j}\n{key} {key} {key}\n" for j in range(21 + i)))
                )
            rng.shuffle(files)
            query = (key, key.lower(), f"  {key} ", f" {key.lower()}  ")[i % 4]
            result.append(
                {"kind": kind, "key": key, "owner": owner, "query": query, "files": files}
            )
    return result
