"""Inventory numeric AIP Markdown files first, then compare offline lexical results."""

import argparse
import asyncio
import json
from hashlib import sha256
from pathlib import Path

if __package__:
    from . import decision_lookup as bench
else:
    import decision_lookup as bench

h, digest = bench.h, bench.digest
SOURCE = "dd07c58c295a41c22ac63acef9545298f8d56768"
REQUESTED = tuple(
    map(
        int,
        """
121 122 123 124 126 127 128 129 130 131 132 133 134 135 136
140 141 142 143 144 145 146 148 149 151 152 153 154 155 156
157 158 159 160 161 162 163 164 165 180 181 184 185 190 191
192 193 194 202 203 210 213 214 215 216 217 231 233 234 235
""".split(),  # noqa: SIM905 - match frozen protocol
    )
)
# Only these three requested files are absent from aip/general at SOURCE.
IDS = tuple(n for n in REQUESTED if n not in (184, 185, 190))


def adapt(raw, n):
    text = raw.decode("utf-8").replace("\r\n", "\n")
    lines = text.split("\n")
    if lines[0] != "---" or "---" not in lines[1:]:
        raise ValueError("front matter")
    stop = lines.index("---", 1)
    ids = [s[3:].strip() for s in lines[1:stop] if s.startswith("id:")]
    if ids != [str(n)]:
        raise ValueError("id mismatch")
    body = "\n".join(lines[stop + 1 :])
    adapted = f"---\ndecision: AIP-{n}\nstatus: proposed\n---\n{body}"
    if not body.strip() or len(adapted.encode()) > h.MAX_FILE or "\x00" in text:
        raise ValueError("body or file limits")
    h.refuse_credentials(adapted)
    return body, adapted


def inventory(directory):
    files, records, errors = [], {}, {}
    refs = {}
    for n in IDS:
        name = f"{n:04}.md"
        path = directory / name
        try:
            raw = path.read_bytes()
            record = records[name] = {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}
            body, markdown = adapt(raw, n)
            record.update(body_sha256=sha256(body.encode()).hexdigest(), chars=len(body))
            keys = [
                k.upper() for k in h.IDENTIFIER.findall(body.casefold()) if k.startswith("aip-")
            ]
            record["references"] = keys
            for key in keys:
                if key != f"AIP-{n}":
                    refs.setdefault(key, set()).add(name)
            record["sections"] = len(bench.chunks([(name, markdown)]))
            files.append((name, markdown))
        except (OSError, UnicodeError, h.CredentialRefused, AssertionError) as exc:
            errors[name] = type(exc).__name__
        except ValueError as exc:
            errors[name] = str(exc)
    if len(IDS) > h.MAX_FILES or sum(r.get("sections", 0) for r in records.values()) > h.MAX_CHUNKS:
        errors["corpus"] = "snapshot limits"
    targets = [f"AIP-{n}" for n in IDS]
    controls = sorted(set(refs) - set(targets))
    absent = next(
        f"AIP-{n}" for n in range(999999, 0, -1) if f"AIP-{n}" not in refs and n not in IDS
    )
    manifest = {
        "source": SOURCE,
        "raw": records,
        "corpus": digest(files),
        "errors": errors,
        "declared": targets,
        "referenced": [k for k in targets if k in refs],
        "controls": controls,
        "absent": absent,
    }
    return files, manifest


def substantive(c):
    # The synthetic declaration occupies the first four lines. An isolated heading is not prose.
    lines = c.text.split("\n")[max(0, 5 - c.first_line) :]
    return any(line.strip() and not h.TITLE.fullmatch(line) for line in lines)


async def capture(files, manifest):
    parts = bench.chunks(files)
    stub = bench.Doubles()
    index = h.HandbookIndex(parts, stub)
    coords = {(c.path, c.first_line): i for i, c in enumerate(parts)}
    owners = {c.decision.id: c.path for c in parts}
    assert owners == {f"AIP-{n}": f"{n:04}.md" for n in IDS}
    rows = {}
    for key in manifest["declared"] + manifest["controls"] + [manifest["absent"]]:
        # Recover the order beyond the 20 visible hits for the displacement check.
        lexical, exact = index._lexical.rank(key)
        full = [i for i in lexical if exact[i]]
        owner = [i for i in full if parts[i].path == owners.get(key)]
        reply = await index.search(key, 20, seconds=0)
        rank = []
        valid = True
        for hit in reply["matches"]:
            i = coords.get((hit["path"], hit["first_line"]), -1)
            rank.append(i)
            c = parts[i]
            expected = c.payload() | {
                "decision": c.decision.id,
                "status": "proposed",
                "effective": None,
                "superseded_by": [],
            }
            valid &= i in full and digest(expected) == digest(hit)
        rows[key] = {
            "rank": rank,
            "owner": owner,
            "body": [i for i in owner if substantive(parts[i])],
            "full": full,
            "valid": valid
            and list(reply) == ["mode", "matches"]
            and reply["mode"] == "lexical_only",
            "response": digest(reply),
        }
    assert not stub.calls
    return rows


def judge(a, c, m):
    keys = m["declared"]
    cited = m["referenced"]
    issues = {}
    assert list(a) == list(c) == keys + m["controls"] + [m["absent"]]
    for key, x in a.items():
        y = c[key]
        checks = {
            "payload": x["valid"] and y["valid"],
            "labels": all(x[k] == y[k] for k in ("owner", "body", "full")),
            "baseline": x["rank"] == x["full"][:20],
            "order": y["rank"] == bench.promote(x["full"], x["owner"])[:20],
            "control": key in keys or x["response"] == y["response"],
            "absence": key != m["absent"] or not (x["rank"] or y["rank"]),
            "owner": key not in keys or bench.ranks(y["rank"], x)[0] == 1,
        }
        if not all(checks.values()):
            issues[key] = [k for k, v in checks.items() if not v]
    scores = {}
    for label, group in (
        ("all", keys),
        ("referenced", cited),
        ("uncited", [k for k in keys if k not in cited]),
    ):
        row = {"n": len(group), "direct_document_hit1": len(group)}
        if group:
            for arm in ("A", "client", "C"):
                values = []
                for k in group:
                    old = a[k]
                    order = c[k]["rank"] if arm == "C" else old["rank"]
                    if arm == "client":
                        order = bench.promote(order, old["owner"])
                    values.append(bench.ranks(order, old))
                row[arm] = bench.metrics(values)
        scores[label] = row
    gain = 0
    if cited:
        ref = scores["referenced"]
        gain = ref["C"]["document"]["hit1"] - ref["A"]["document"]["hit1"]
    utility = {
        k: scores["all"]["C"]["content"][k] - scores["all"]["A"]["content"][k]
        for k in ("hit1", "hit3")
    }
    gates = {
        "owner_order_controls": not issues,
        "sufficient": len(cited) >= 20,
        "gain": bool(cited) and gain * 100 >= 5 * len(cited),
        "utility": min(utility.values()) >= 0,
    }
    return {
        "scores": scores,
        "control_count": len(m["controls"]),
        "issues": issues,
        "referenced_gain": gain / len(cited) if cited else None,
        "utility_delta": utility,
        "gates": gates,
        "passed": all(gates.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--inventory", type=Path)
    action.add_argument("--score", type=Path, nargs=2, metavar=("DIRECTORY", "MANIFEST"))
    action.add_argument("--compare", type=Path, nargs=2)
    args = parser.parse_args()
    scripts = [sha256(Path(p).read_bytes()).hexdigest() for p in (__file__, bench.__file__)]
    if args.inventory:
        _, result = inventory(args.inventory)
    elif args.score:
        directory, manifest = args.score
        head = bench.identity()
        files, m = inventory(directory)
        assert not m["errors"] and m == json.loads(manifest.read_bytes()), (
            "Inventory incomplete or changed"
        )
        result = {
            **head,
            "manifest": m,
            "scripts": scripts,
            "orders": {
                name: asyncio.run(capture(group, m))
                for name, group in (("forward", files), ("reverse", files[::-1]))
            },
        }
        assert bench.identity() == head
    else:
        a, c = [json.loads(p.read_bytes()) for p in args.compare]
        assert a["head"] == bench.BASE and a["tree"] != c["tree"]
        assert a["manifest"] == c["manifest"] and a["scripts"] == c["scripts"] == scripts
        m = a["manifest"]
        assert not m["errors"] and m["declared"] == [f"AIP-{n}" for n in IDS]
        orders = {
            name: judge(a["orders"][name], c["orders"][name], m) for name in ("forward", "reverse")
        }
        result = {
            "heads": [a["head"], c["head"]],
            "records": [digest(a), digest(c)],
            "corpus": m["corpus"],
            "orders": orders,
            "passed": all(row["passed"] for row in orders.values()),
        }
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    main()
