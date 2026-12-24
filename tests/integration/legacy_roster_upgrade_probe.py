"""Explicit disposable old -> fixed -> old CLI/HTTP compatibility measurement.

Run only against trusted local source archives of the stated revisions.
It never reads an existing team directory or inherited credential environment.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx

from tests.integration.test_team_enterprise_config import (
    CATALOG,
    PLATFORM,
    _credentials,
    _headers,
    _ledger_notes,
    _legacy_dense_config,
    _observe,
    _serve,
    _write,
)


def _roundtrip(cfg: Path, env: dict[str, str], runtimes: tuple[Path, ...]) -> None:
    ids: list[str] = []
    evidence: dict = {}
    for runtime in runtimes:
        os.chdir(runtime)
        started = perf_counter()
        with _serve(cfg, env) as (origin, _), httpx.Client(base_url=origin, trust_env=False) as api:
            elapsed = (perf_counter() - started) * 1000
            if not ids:
                ids = _ledger_notes(api, env, "writer")
                evidence = _observe(api, env, ids)
                assert evidence["records"][0]["revision_state"] == "inactive"
                assert evidence["records"][1]["revision_state"] == "active"
            assert _observe(api, env, ids) == evidence
            granted = api.get(CATALOG, headers=_headers(env, "reader"))
            assert granted.status_code == 200 and len(granted.json()["spaces"]) == 128
            denied = api.post(
                PLATFORM + "/remember", headers=_headers(env, "reader"), json={"text": "denied"}
            )
            assert denied.status_code == 403
            print(f"{runtime.name} startup_ms={elapsed:.1f} exact_history=True")


def _prior_refusal(cfg: Path, intermediate: Path) -> None:
    checked = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; from morgan_brain.surfaces.team_config import read_config;"
            " read_config(Path(__import__('sys').argv[1]))",
            str(cfg),
        ],
        cwd=intermediate,
        env={"PATH": os.defpath, "PYTHONPATH": str(intermediate)},
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert checked.returncode != 0 and b"expansion budget exceeded" in checked.stderr
    print("before-compat rejected fixture: True")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", required=True, type=Path)
    parser.add_argument("--intermediate", required=True, type=Path)
    args = parser.parse_args()
    current, old, intermediate = Path.cwd(), args.legacy.resolve(), args.intermediate.resolve()
    with TemporaryDirectory(prefix="morgan-legacy-") as scratch:
        root = Path(scratch)
        cfg, env = root / "team.json", _credentials()
        configuration = _legacy_dense_config(root, env)
        _write(cfg, configuration)
        print(f"bytes={cfg.stat().st_size} agents=256 spaces=128 teams=8")
        try:
            _roundtrip(cfg, env, (old, current, old))
            _prior_refusal(cfg, intermediate)
        finally:
            os.chdir(current)


if __name__ == "__main__":
    main()
