"""Independent synthetic handbook families for the decision lookup confirmation panel."""

from random import Random

_RULES = (
    ("Room bookings", "Reserve a room at the desk.", "Reserve rooms in the shared calendar."),
    ("Poster sizes", "Print notices on A4 paper.", "Use A3 paper for the lobby display."),
    ("Reading lists", "Sort titles by author.", "Group titles by genre, then by author."),
    ("Workshop kits", "Store kits in the cart.", "Return kits to the marked shelf after class."),
    ("Exhibit labels", "Place dates below the caption.", "Put the year before the artist name."),
    ("Book swaps", "Collect donations on Mondays.", "Accept books during weekend open hours."),
    ("Quiet hours", "Keep the gallery quiet until noon.", "Set aside the west room all day."),
    ("Story sessions", "Use the rug by the window.", "Meet in the courtyard when it is dry."),
)
_BRANCHES = ("Park", "Orchard", "Market", "River", "Hill", "Lakeside")
_DESKS = (
    "Welcome",
    "Displays",
    "Audio",
    "Printing",
    "Reading room",
    "Crafts",
    "Checkout",
    "Sorting",
    "Events",
    "Courtyard",
    "Garden",
    "Workshops",
    "Donations",
    "Fiction",
    "Local history",
    "Poetry",
    "Maps",
    "Language exchange",
    "Periodicals",
    "Music",
    "Study rooms",
    "Gallery",
)


def _header(code, month, replaces=None):
    state, year = ("accepted", 2025) if replaces else ("superseded", 2024)
    link = f"supersedes: {replaces}\n" if replaces else ""
    return f"---\ndecision: {code}\nstatus: {state}\neffective: {year}-{month:02}-01\n{link}---\n"


def _reference(kind, key, branch, topic):
    if kind == "link":
        return []
    if kind == "body":
        note = (
            f"# {branch} volunteer induction\nFile {key} with last year's handouts. "
            f"The green folder lists {key} twice. Keep one copy of {key}.\n"
        )
    elif kind == "heading":
        note = f"# {key} discussion\nThe {branch} committee met in the east hall.\n"
    elif kind == "path":
        return [(f"minutes/{key}.md", f"# Notes from {branch}\nThe next meeting is in May.\n")]
    elif kind == "moved":
        return [("guide.md", f"# Earlier guidance\nThe archive now holds {key} on {topic}.\n")]
    else:
        assert kind == "crowd"
        note = "".join(
            f"## {desk} handover\nCheck the {branch} folder for the old {key} notice.\n"
            for desk in _DESKS
        )
    return [("committee/notes.md", note)]


def families():
    rng = Random(58963)  # noqa: S311 -- reproducible document layout
    locations = [(branch, rule) for branch in _BRANCHES for rule in _RULES]
    rng.shuffle(locations)
    codes = rng.sample(range(720000, 810000), len(locations))
    cases = []
    for kind in ("link", "body", "heading", "path", "moved", "crowd"):
        variants = list(range(8))
        rng.shuffle(variants)
        for flags in variants:
            branch, (topic, old, new) = locations.pop()
            key = f"LOG-{codes.pop()}"
            query = key.lower() if flags & 1 else key
            if flags & 2:
                query = f"  {query} "
            month = rng.randint(1, 12)
            title = f"{branch} library / {topic}"
            slug = f"{branch.lower()}/{topic.lower().replace(' ', '-')}"
            location = "archive/2024/guide.md" if kind == "moved" else "guide.md"
            owner = f"{slug}/{location}"
            earlier = _header(key, month) + f"# {title}\n{old}\n"
            if flags & 4:
                earlier += f"Use {key} on the printed checklist.\n"
            latest = _header(f"LOG-{910000 + len(cases)}", month, key)
            latest += f"# {title} update\n{new}\n"
            files = [(owner, earlier), (f"{slug}/current.md", latest)]
            for path, text in _reference(kind, key, branch, topic):
                files.append((f"{slug}/{path}", text))
            rng.shuffle(files)
            cases.append(
                {
                    "kind": kind,
                    "key": key,
                    "query": query,
                    "owner": owner,
                    "files": files,
                }
            )
    rng.shuffle(cases)
    return cases
