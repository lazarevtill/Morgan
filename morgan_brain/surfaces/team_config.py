"""The team configuration file: spaces, agents, teams, and what each agent may do."""

from __future__ import annotations

import io
import json
import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SecretStr, ValidationError

from morgan_brain.team_handbook import HandbookEmbedding, HandbookSource

Permission = Literal["read", "write"]
Grants = Mapping[str, frozenset[Permission]]
PageBudget = Literal[2048, 4096, 8192, 16384, 32768, 65536]
SLUG = re.compile(r"[a-z][a-z0-9-]{0,47}")
TOKEN = re.compile(r"[A-Za-z0-9_-]{43,128}")
TOKEN_ENV = re.compile(r"MORGAN_TEAM_KEY_[A-Z][A-Z0-9_]{0,70}")
# HTTP callers stay bounded independently of the operator-owned configuration.
MAX_BODY = 65536
MAX_CONFIG_BYTES = 16 * 1024 * 1024
MAX_AGENTS = 10_000
MAX_SPACES = 2_048
MAX_TEAMS = 2_048
# Charge inheritance by memberships and grant applications, including duplicates.
MAX_MEMBERSHIPS = 100_000
MAX_GRANT_APPLICATIONS = 250_000
# Preserve every formerly admissible file. These are separate from the HTTP cap,
# even though the previous operator input limit used the same numeric value.
LEGACY_CONFIG_BYTES = 65_536
LEGACY_AGENTS = 256
LEGACY_SPACES = 128
LEGACY_TEAMS = 128
# Every team member occupies >=3 JSON bytes and every grant >=12.
# With m<=256 and g<=128, m*g <=15*(3*m+12*g).
LEGACY_GRANT_APPLICATIONS = 15 * LEGACY_CONFIG_BYTES


def reason(error: Exception) -> str:
    """What to tell the operator: Morgan's own refusals, and only the kind of any other error,
    which may quote what it failed on."""
    quoting = (OSError, UnicodeError, ValidationError, json.JSONDecodeError, sqlite3.Error)
    return type(error).__name__ if isinstance(error, quoting) else str(error)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class AgentConfig(Strict):
    token_env: str
    grants: dict[str, list[Permission]] = Field(default_factory=dict, max_length=MAX_SPACES)


class TeamConfig(Strict):
    """A named set of agents that share grants, in addition to each agent's own."""

    members: list[str] = Field(min_length=1, max_length=MAX_AGENTS)
    grants: dict[str, list[Permission]] = Field(min_length=1, max_length=MAX_SPACES)


class NoteEmbedding(HandbookEmbedding):
    dimension: int = Field(ge=1, le=4096)


class Config(Strict):
    _legacy_admission: bool = PrivateAttr(default=False)
    version: Literal[1]
    data_dir: str
    max_db_pages_per_space: PageBudget = 16_384
    spaces: list[str] = Field(min_length=1, max_length=MAX_SPACES)
    agents: dict[str, AgentConfig] = Field(min_length=1, max_length=MAX_AGENTS)
    teams: dict[str, TeamConfig] = Field(default_factory=dict, max_length=MAX_TEAMS)
    handbooks: dict[str, list[HandbookSource]] = Field(default_factory=dict, max_length=16)
    handbook_embedding: HandbookEmbedding | None = None
    handbook_reranker: HandbookEmbedding | None = None
    note_embedding: NoteEmbedding | None = None
    note_reranker: HandbookEmbedding | None = None
    # The client gives up after ten seconds.
    recall_deadline_seconds: float = Field(default=4.0, ge=1, le=9)

    @classmethod
    def from_bytes(cls, data: bytes) -> Config:
        if len(data) > MAX_CONFIG_BYTES:
            raise ValueError("Team configuration is too large")
        decoded = decode(data)
        version = decoded.get("version") if isinstance(decoded, dict) else None
        if not isinstance(version, int) or isinstance(version, bool):
            raise TypeError("Invalid team configuration version")
        config = cls.model_validate(decoded)
        cls._mark_file_admission(config, len(data))
        return config

    def _mark_file_admission(self, size: int) -> None:
        self._legacy_admission = size <= LEGACY_CONFIG_BYTES and self._legacy_shape()

    def _legacy_shape(self) -> bool:
        return (
            len(self.agents) <= LEGACY_AGENTS
            and len(self.spaces) <= LEGACY_SPACES
            and len(self.teams) <= LEGACY_TEAMS
            and all(len(agent.grants) <= LEGACY_SPACES for agent in self.agents.values())
            and all(
                len(team.members) <= LEGACY_AGENTS and len(team.grants) <= LEGACY_SPACES
                for team in self.teams.values()
            )
        )

    def grant_application_limit(self) -> int:
        if self._legacy_admission and self._legacy_shape():
            return LEGACY_GRANT_APPLICATIONS
        return MAX_GRANT_APPLICATIONS


@dataclass(frozen=True)
class Agent:
    name: str
    token: SecretStr = field(repr=False)
    grants: Grants


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(_: str) -> None:
    raise ValueError("Non-standard JSON constant")


def decode(data: bytes) -> Any:
    return json.loads(
        data.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_invalid_constant
    )


def read_config(path: Path) -> Config:
    """The configuration with every name in it resolved. No secret or storage is touched."""
    # One large read can reserve the full 16 MiB even for a small roster.
    with path.open("rb") as source, io.BytesIO() as buf:
        while block := source.read(min(io.DEFAULT_BUFFER_SIZE, MAX_CONFIG_BYTES + 1 - buf.tell())):
            buf.write(block)
            if buf.tell() > MAX_CONFIG_BYTES:
                raise ValueError("Team configuration is too large")
        data = buf.getvalue()
    try:
        config = Config.from_bytes(data)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Invalid team configuration") from None
    root = Path(config.data_dir)
    if not root.is_absolute() or root != root.resolve() or root == root.parent:
        raise ValueError("Use an absolute, non-symlink team data directory")
    if len(set(config.spaces)) != len(config.spaces) or not all(map(SLUG.fullmatch, config.spaces)):
        raise ValueError("Space identifiers must be unique lowercase slugs")
    if config.note_embedding is not None:
        config.note_embedding.local_endpoint()
    if config.note_reranker is not None:
        if config.note_embedding is None:
            raise ValueError("A note reranker needs a note embedding model")
        config.note_reranker.local_endpoint()
    effective_grants(config)
    return config


def _checked_grants(
    grants: Mapping[str, list[Permission]], spaces: frozenset[str]
) -> dict[str, frozenset[Permission]]:
    if not grants.keys() <= spaces or any(
        not permissions or len(set(permissions)) != len(permissions)
        for permissions in grants.values()
    ):
        raise ValueError("Grants must name configured spaces and unique permissions")
    return {space: frozenset(permissions) for space, permissions in grants.items()}


def _require_grant_budget(config: Config) -> None:
    memberships = sum(len(team.members) for team in config.teams.values())
    direct = sum(len(agent.grants) for agent in config.agents.values())
    inherited = sum(len(team.members) * len(team.grants) for team in config.teams.values())
    if memberships > MAX_MEMBERSHIPS or direct + inherited > config.grant_application_limit():
        raise ValueError("Team membership or grant expansion budget exceeded")


def effective_grants(config: Config) -> dict[str, dict[str, frozenset[Permission]]]:
    """What each agent may do: its own grants and those of every team it is a member of."""
    _require_grant_budget(config)
    spaces = frozenset(config.spaces)
    result = {name: _checked_grants(agent.grants, spaces) for name, agent in config.agents.items()}
    for name, team in config.teams.items():
        if (
            not SLUG.fullmatch(name)
            or len(set(team.members)) != len(team.members)
            or not result.keys() >= set(team.members)
        ):
            raise ValueError("A team needs a lowercase slug and distinct, configured agents")
        grants = _checked_grants(team.grants, spaces)
        for member in team.members:
            for space, permissions in grants.items():
                result[member][space] = result[member].get(space, frozenset()) | permissions
    if not all(result.values()):
        raise ValueError("Grants are missing for an agent: give it or its team a space")
    return result


def agents_of(config: Config, env: Mapping[str, str]) -> tuple[Agent, ...]:
    """The agents with their credentials, which only the environment holds."""
    agents: list[Agent] = []
    used: set[str] = set()
    for name, grants in effective_grants(config).items():
        variable = config.agents[name].token_env
        if not SLUG.fullmatch(name) or not TOKEN_ENV.fullmatch(variable):
            raise ValueError("Invalid agent identifier or credential variable")
        token = env.get(variable, "")
        if not TOKEN.fullmatch(token) or token in used:
            raise ValueError("Each agent needs a distinct, high-entropy credential")
        used.add(token)
        agents.append(Agent(name, SecretStr(token), grants))
    return tuple(agents)
