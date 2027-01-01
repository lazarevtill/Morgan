"""A pinned handbook must preserve the configured order across Git listings."""

import pytest

from morgan_brain import team_handbook as handbook
from tests.benchmarks.handbook_requests import git as fixture_git


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> handbook.HandbookSource:
    root = tmp_path_factory.mktemp("handbook").resolve()
    fixture_git(root, "init", "-q", "--template=")
    files = [f"{'docs/sub/' if i % 2 else ''}note-{i}.md" for i in reversed(range(35))]
    (root / "docs/sub").mkdir(parents=True)
    for i, path in enumerate(files):
        (root / path).write_text(f"Section {i % 32}\n", encoding="utf-8")
    (root / "invalid.md").write_bytes(b"\0")
    (root / "bad.md").write_bytes(b"x" * (handbook.CHUNK_CHARS + 1))
    (root / "archive.md").mkdir()
    (root / "archive.md/index.md").write_bytes(b"Index\n")
    fixture_git(root, "add", "--", ".")
    fixture_git(root, "commit", "-qm", "pin")
    return handbook.HandbookSource(
        name="guide", checkout=str(root), commit=fixture_git(root, "rev-parse", "HEAD"), files=files
    )


@pytest.mark.parametrize("missing", [False, True])
def test_order_and_reads_across_groups(source, monkeypatch, missing):
    files = source.files.copy()
    calls = []
    git = handbook._git

    def trace(root, *args):
        calls.append(args)
        return git(root, *args)

    monkeypatch.setattr(handbook, "_git", trace)
    if missing:
        files[33] = "absent.md"
        with pytest.raises(ValueError, match="absent from the pinned commit"):
            handbook.load_handbooks([source.model_copy(update={"files": files})])
    else:
        chunks = handbook.load_handbooks([source])
        assert [(c.path, c.text) for c in chunks] == [
            (path, f"Section {i % 32}") for i, path in enumerate(files)
        ]
    assert [args for args in calls if args[0] == "ls-tree"] == [
        ("ls-tree", "-zl", source.commit, "--", *group) for group in (files[:32], files[32:])
    ]
    assert sum(args[0] == "cat-file" for args in calls) == (33 if missing else 35)


@pytest.mark.parametrize("bad", ["duplicate", "extra", "unterminated"])
def test_refuse_invalid_listing(source, monkeypatch, bad):
    git = handbook._git

    def malformed(root, *args):
        data = git(root, *args)
        if args[0] != "ls-tree":
            return data
        if bad == "unterminated":
            return data[:-1]
        entry = data.split(b"\0", 1)[0]
        if bad == "extra":
            entry = entry.partition(b"\t")[0] + b"\tother.md"
        return data + entry + b"\0"

    monkeypatch.setattr(handbook, "_git", malformed)
    with pytest.raises(ValueError):
        handbook.load_handbooks([source])


@pytest.mark.parametrize("later", ["missing.md", "../invalid.md"])
def test_first_invalid_file_wins(source, monkeypatch, later):
    git = handbook._git

    def checked(root, *args):
        assert "../invalid.md" not in args
        return git(root, *args)

    monkeypatch.setattr(handbook, "_git", checked)
    invalid = source.model_copy(update={"files": ["invalid.md", later]})
    with pytest.raises(ValueError, match="Only inline UTF-8"):
        handbook.load_handbooks([invalid])


@pytest.mark.parametrize(
    ("files", "reason"),
    [
        (["bad.md", "archive.md", "archive.md/missing.md"], "overlong line"),
        (["archive.md", "bad.md", "archive.md/missing.md"], "Only regular Git blobs"),
        (["archive.md/missing.md", "archive.md", "bad.md"], "absent from the pinned commit"),
    ],
)
def test_markdown_directory_preserves_first_failure(source, files, reason):
    with pytest.raises(ValueError, match=reason):
        handbook.load_handbooks([source.model_copy(update={"files": files})])


def test_markdown_directory_accepts_nested_files(source):
    files = ["note-0.md", "archive.md/index.md"]
    chunks = handbook.load_handbooks([source.model_copy(update={"files": files})])
    assert [c.path for c in chunks] == files
    assert chunks[1].text == "Index"
