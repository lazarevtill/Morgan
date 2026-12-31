"""Read one fact across three timelines and four query cutoffs in disposable databases."""

import asyncio
import json
from argparse import Namespace
from datetime import UTC, datetime, timedelta
from tempfile import TemporaryDirectory

from pydantic_settings import BaseSettings, PydanticBaseSettingsSource

from morgan_brain.composition import build_memory_context
from morgan_brain.config import Settings
from morgan_brain.models import Memory, TemporalFact
from morgan_brain.surfaces.cli.commands import cmd_evidence
from morgan_brain.surfaces.cli.render import RENDERERS

START = datetime(2026, 1, 1, tzinfo=UTC)
END = START + timedelta(days=1)
STEP = timedelta(microseconds=1)
SCOPE = {"user_id": "u", "project": "p"}


class ObserverSettings(Settings):
    """Only explicit fixture settings and defaults, never ambient configuration."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)


async def observe(directory, case):
    settings = ObserverSettings(
        data_dir=directory, owner_user_id="u", embedding_backend="none", _env_file=None
    )
    ctx = build_memory_context(settings)
    event = Memory(**SCOPE, id="s", content="Tea", source="user_stated", created_at=START)
    fact = TemporalFact(
        **SCOPE,
        id="f",
        subject="user",
        predicate="prefers",
        object="tea",
        source="agent_inferred",
        support_event_ids=["s"],
    )
    try:
        await ctx.gate.store(event)
        await ctx.gate.upsert_fact(fact, now=START)
        if case == "closed":
            await ctx.gate.close_fact("f", **SCOPE, now=END)
        if case == "replaced":
            later = fact.model_copy(update={"id": "g", "object": "juice", "valid_from": END})
            await ctx.gate.upsert_fact(later, now=START)
    finally:
        ctx.conn.close()

    for cutoff in (None, END - STEP, END, END + STEP):
        args = Namespace(ids=["f"], effective_at=cutoff and cutoff.isoformat())
        packet = await cmd_evidence(args, settings, "p")
        if packet["results"][0]["support_state"] != "current":
            raise ValueError("Expected unchanged source support")
        yield RENDERERS["evidence"](packet)


async def main():
    results = {}
    for case in ("open", "closed", "replaced"):
        with TemporaryDirectory() as directory:
            results[case] = [line async for line in observe(directory, case)]
    print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
