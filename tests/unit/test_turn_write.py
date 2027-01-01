"""Small synthetic checks. No timed panels."""

from itertools import count

import pytest

from tests.benchmarks import turn_write as tw


def test_exact_cutoffs():
    block = {"S": [100] * 16, "I": [110] * 16, "D": [[30, 25]] * 16, "P": [27] * 16}
    result = tw.score([block] * 8)
    assert result["valid"] and result["opportunity"]
    assert not tw.score([dict(block, S=[99] * 16)] * 8)["valid"]
    assert not tw.score([dict(block, P=[28] * 16)] * 8)["opportunity"]


@pytest.mark.asyncio
@pytest.mark.parametrize("vector", [False, True])
async def test_matching_clones(tmp_path, monkeypatch, vector):
    ticks = count()
    monkeypatch.setattr(tw, "tick", lambda: next(ticks))
    seed = tmp_path / "seed.db"
    await tw.prepare(seed, 32, vector)
    stamps = set()
    for arm in "SIP":
        path = tw.shutil.copyfile(seed, tmp_path / "copy.db")
        times, deletes, stamp = await tw.block(path, 32, vector, arm)
        assert times == [5 if arm == "I" else 1] * 16
        assert deletes == ([[1, 1]] * 16 if arm == "I" else [])
        stamps.add(stamp)
    assert len(stamps) == 1
    with tw.closing(tw.open_db(str(seed))) as conn:
        result = tw.diagnostic(conn, ["unused1", "unused2"])
    assert min(result["delete_steps"]) > 0 and result["probe_steps"] > 0
