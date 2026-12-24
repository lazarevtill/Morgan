"""Single source of configuration. All variables are MORGAN_-prefixed.

A process has one settings object: its entrypoint builds it once with ``settings_for(surface)``
and passes it down, and nothing below a surface reads configuration of its own. Which ``.env``
files that reads belongs to the surface (``env_files_for``), and the environment overrides them.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from pydantic import Field, PrivateAttr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

#: The one source for `morgan import`'s canary interval default. `Settings.import_canary_every`
#: and `app/chatgpt_import.py::import_chatgpt`'s own `canary_every` parameter (for a caller
#: that builds no `Settings`) both read this, so the two can never drift apart.
DEFAULT_IMPORT_CANARY_EVERY = 50


#: What a retrieval model's documentation puts before a question, and never before a stored text,
#: by a part of the model's name with ":" read as "-". Only models measured to gain from theirs
#: are listed: of the held-out LoCoMo answers, Qwen3-Embedding finds 0.72 in its first 8 with it
#: and 0.69 without at 0.6B, 0.69 and 0.66 at 8B. mxbai-embed-large gains nothing, and the 4B
#: is unmeasured (docs/measurements/2026-12-retrieval-quality.md).
_QUERY_PREFIXES = dict.fromkeys(
    ("qwen3-embedding-0.6b", "qwen3-embedding-8b"),
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
)


def default_data_dir() -> str:
    """Where the one database lives when ``MORGAN_DATA_DIR`` is not set.

    ``$XDG_DATA_HOME/morgan`` (``~/.local/share/morgan``) -- a location that does not move
    with the working directory. A relative default gave every repository the ``morgan`` CLI
    was run from its own empty brain; a brain that is supposed to be reachable from every
    project needs a home that is the same from every project.
    """
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return str(Path(base) / "morgan")


def user_config_file() -> Path:
    """The owner's persistent configuration: ``$XDG_CONFIG_HOME/morgan/.env``.

    Read by every surface, first. Same reason as ``default_data_dir``: a ``.env`` that is only
    found in one directory configures the CLI in exactly that one directory, and the CLI's
    whole point is running from every other one.
    """
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "morgan" / ".env"


#: Where a request comes in. Each reads its own list of ``.env`` files.
Surface = Literal["cli", "mcp"]


class EnvFileRead(TypedDict):
    """One ``.env`` file a settings object was built from, and whether it was there."""

    path: str
    present: bool


def env_files_for(surface: Surface) -> tuple[Path, ...]:
    """The ``.env`` files *surface* reads, in read order: a later file overrides an earlier
    one, and a real environment variable overrides every file.

    The CLI is run by the owner in a folder they chose, so a ``./.env`` there is theirs and
    overrides the user file -- a checkout of this repository keeps its dev overrides that way.
    ``morgan-mcp`` is started by a client in whatever folder that client has open, so a
    ``./.env`` there belongs to whatever project is open, and a stale one would move the server
    to another database: it reads the user file only.
    """
    user = user_config_file()
    return (user, Path.cwd() / ".env") if surface == "cli" else (user,)


def _expand_path(value: str, setting: str) -> Path:
    """An unresolved home is invalid configuration, not a library traceback."""
    try:
        return Path(value).expanduser()
    except RuntimeError:
        # pathlib uses RuntimeError for an unknown ~user (or unavailable current home).
        # ValueError makes this a normal Pydantic validation failure; omit the input path.
        raise ValueError(f"Cannot resolve the home directory in {setting}") from None


class Settings(BaseSettings):
    # No env_file here: which files are read is the surface's, passed at construction by
    # settings_for(). A Settings built directly reads the environment only.
    model_config = SettingsConfigDict(
        env_prefix="MORGAN_",
        extra="ignore",
        # A model-level validation error otherwise prints all supplied settings,
        # including provider and inbound API keys, in startup diagnostics.
        hide_input_in_errors=True,
    )

    # --- Identity (single-owner now; multi-tenant-ready) ---
    owner_user_id: str = "owner"
    #: INBOUND: the bearer token clients present to ``morgan-mcp --transport http``. The
    #: placeholder means "no key configured", which is allowed on loopback only -- see
    #: ``network.assert_safe_bind``.
    api_key: str = "change-me"

    # --- The MCP listener (streamable-HTTP transport; stdio needs neither) ---
    mcp_host: str = "127.0.0.1"
    mcp_port: int = Field(default=8090, gt=0, lt=65536)

    # --- The model server: any OpenAI-compatible endpoint; llama-server by default ---
    # The localhost default is a dev convenience for a fresh clone. The expected topology is
    # a remote llama-server on a GPU box reached over an overlay network from every client.
    llm_endpoint: str = "http://localhost:8081/v1"
    llm_model: str = "qwen2.5:7b"
    # Explicit capability selection; construction makes no model/counter requests.
    strict_context_backend: Literal["disabled", "llamacpp"] = "disabled"
    strict_context_tokens: int = Field(default=4096, gt=0, le=1048576)
    strict_context_output_tokens: int = Field(default=256, gt=0, le=4096)
    strict_context_safety_tokens: int = Field(default=32, ge=0, le=65536)

    @model_validator(mode="after")
    def strict_context_reserves(self) -> Settings:
        if (
            self.strict_context_tokens
            <= self.strict_context_output_tokens + self.strict_context_safety_tokens
        ):
            raise ValueError("Strict context budget must exceed output and safety reserves")
        return self

    #: Finds English and Russian memories (``docs/measurements/2026-12-retrieval-quality.md``).
    #: A database keeps the model that wrote it: another one is refused until `morgan reembed`.
    embedding_model: str = "qwen3-embedding:0.6b"
    #: Where embeddings are requested. Empty means the chat endpoint above serves both,
    #: which is the common single-server case. Set it when the chat server has embeddings
    #: disabled: llama-server loads one model per process, so an embedding model is a
    #: second server at a second address, and without this there is no way to say so.
    embedding_endpoint: str = ""
    #: OUTBOUND: the key Morgan presents TO the model server (llama-server's ``--api-key``).
    #: Not ``api_key`` above -- the two point in opposite directions. Empty by default.
    llm_api_key: str = ""
    #: OUTBOUND: the key Morgan presents TO the embedding server, when ``embedding_endpoint``
    #: addresses a separate one. Sent instead of ``llm_api_key`` so the owner's chat credential
    #: never reaches a host it was never meant for; without a separate endpoint, embeddings go
    #: to the chat host and carry ``llm_api_key``, as they must -- there is no second host to
    #: give a key to. Empty by default, like ``llm_api_key``; a secret, never logged or echoed.
    embedding_api_key: str = ""
    #: Request timeout (seconds) for one chat call. Sized for a network hop under GPU load,
    #: not a loopback socket. Embedding calls do not use it: they have the budgets below.
    llm_timeout_seconds: float = Field(default=120.0, gt=0.0)
    #: How long (seconds) one embedding call may keep retrying a host that answered slowly,
    #: with a server error (a 501 aside: that server serves no embeddings) or a 429, or dropped
    #: the connection -- as a cold host loading its model does -- before it fails, for a
    #: command or a tool call. A bound on the wall time of the whole call, attempts and backoff
    #: included, counted once the call's HTTP client is built.
    embedding_retry_budget_seconds: float = Field(default=60.0, gt=0.0)
    #: The same bound for an import (``morgan import``), which has thousands of calls to make
    #: and no one waiting on any single one of them.
    embedding_import_retry_budget_seconds: float = Field(default=600.0, gt=0.0)
    #: How long (seconds) an embedding call keeps retrying a host it cannot connect to at all
    #: (refused, DNS, connect timeout): the host is off or the address is wrong, and waiting
    #: on it helps no one. Counted from the call's first attempt, and only until a connection
    #: is made; after that every failure counts against the budget above.
    embedding_unreachable_budget_seconds: float = Field(default=5.0, gt=0.0)
    #: The wait (seconds) before an embedding call's first retry, doubling before each next.
    #: A retry is made only while this much of the budget is left for it -- the wait before it
    #: shrinks to leave that -- so no retry runs the call past its budget.
    embedding_retry_backoff_seconds: float = Field(default=0.5, gt=0.0)
    #: The longest (seconds) the doubling wait grows to, so a long budget -- an import's -- keeps
    #: asking at a steady rate and a host that has come up is asked again within this long.
    embedding_retry_backoff_max_seconds: float = Field(default=2.0, gt=0.0)
    #: The longest (seconds) one embedding attempt may take, and never longer than what is left
    #: of the call's budget. 50 s covers a cold host's first load from disk (43 s measured).
    embedding_timeout_seconds: float = Field(default=50.0, gt=0.0)
    #: How long (seconds) ``morgan doctor`` waits for each model server to answer its one
    #: request before calling it unreachable. Sized for a cold embedding host, which loads its
    #: model on the first request after idle (43 s measured): a host that is loading answers.
    doctor_probe_timeout_seconds: float = Field(default=60.0, gt=0.0)
    #: A server that answers ``morgan doctor`` after more than this many seconds is reported
    #: ``slow`` rather than ``reachable`` -- it works, and the next request will be quicker.
    doctor_slow_after_seconds: float = Field(default=2.0, gt=0.0)
    #: How structured output (fact consolidation) is requested. ``json_schema`` is native
    #: constrained decoding, which llama-server and Ollama's /v1 both support; ``json_object``
    #: for servers that only guarantee an object; ``prompted`` asks in the prompt and
    #: validates the answer.
    llm_json_mode: Literal["json_schema", "json_object", "prompted"] = "json_schema"

    # --- The one database ---
    # data_dir is the directory the SQLite database lives in: ``{data_dir}/morgan.db`` unless
    # temporal_db_url overrides it. Defaults to ``$XDG_DATA_HOME/morgan``; ``~`` is expanded.
    data_dir: str = Field(default_factory=default_data_dir)
    #: "" → derived from data_dir (sqlite:///{data_dir}/morgan.db).
    temporal_db_url: str = ""
    #: Where ``morgan snapshot`` writes its VACUUM INTO copies. "" → derived from data_dir
    #: ({data_dir}/snapshots), the same way temporal_db_url derives its path.
    snapshot_dir: str = ""
    #: PRAGMA busy_timeout (milliseconds): how long a connection waits on another process's
    #: lock before giving up with "database is locked". Every connection Morgan writes through
    #: waits this long -- each memory command's and each morgan-mcp tool call's, and those of
    #: ``morgan snapshot``, ``restore``, ``migrate`` and the snapshot ``forget`` takes -- and
    #: so does ``doctor``'s read-only one.
    db_busy_timeout_ms: int = Field(default=5000, gt=0)
    #: Must match the embedding model's output dimension (mxbai-embed-large → 1024,
    #: nomic-embed-text → 768). Checked against the active embedding space's width, from the
    #: database alone, when it is opened; nothing is embedded to check it.
    embedding_dim: int = 1024
    #: The lowest cosine a fresh embedding may have against the active space's fingerprint,
    #: string by string, or against a stored row's vector, before the model answering is
    #: called a different one. The value belongs to the embedding model, like the relevance
    #: floor's: for qwen3-embedding:8b (4,096 wide), re-embedding 500 stored rows under seven
    #: batch, concurrency and cold-start conditions never went below 0.99820, and the worst
    #: first percentile was 0.99860 (docs/measurements/2026-09-phase0-baseline.md). Other
    #: models are unmeasured.
    embedding_fingerprint_tolerance: float = Field(default=0.995, gt=0.0, le=1.0)
    #: How many stored memories ride along on the first embedding request when the active space
    #: has no fingerprint yet: it is recorded only if their fresh vectors match the stored ones.
    #: At least one: zero would record whatever model happened to answer first.
    embedding_fingerprint_sample_rows: int = Field(default=5, ge=1)
    #: How many memories ``morgan import`` stores before it re-checks the active embedding
    #: space against its recorded fingerprint (``MemoryGate.check_embedding_space``), and once
    #: more at the end for whatever was stored since the last check. Bounds how many memories
    #: a model that is *still* answering wrong when a check runs can reach before it is named;
    #: it does not catch a transient bad vector that recovers before the next check -- that is
    #: what ``morgan doctor --vectors``'s full re-embed sample is for. Counts only memories the
    #: importer actually embedded and stored; a piece already stored under an unchanged id
    #: costs no embedding and does not count. ``ge=1``: a value below 1 divides by zero.
    import_canary_every: int = Field(default=DEFAULT_IMPORT_CANARY_EVERY, ge=1)
    #: How many stored vectors ``doctor --vectors`` draws for its re-embed-and-compare audit,
    #: spread evenly across the active space's table. 180 is enough to notice a server that
    #: answered a handful of rows wrong without re-embedding the whole archive on every run.
    vector_audit_sample_rows: int = Field(default=180, gt=0)
    #: What is put before a recall's question when it is embedded; stored memories are embedded
    #: as written, so changing it re-embeds nothing. ``None`` leaves the choice to
    #: ``query_prefix``, and an empty value sends the question alone.
    embedding_query_prefix: str | None = None
    #: "provider" → call the configured embedding endpoint. "hash" → a deterministic sha256
    #: stub, whose vectors mean nothing: for tests. "none" → no model: memories are stored
    #: without a vector and found by their words, until ``morgan reembed`` adds the vectors.
    embedding_backend: Literal["provider", "hash", "none"] = "provider"
    #: How far the best match must stand above the weaker results the same query pulled up
    #: before recall returns anything at all. ``None`` -- the default -- means no floor, and
    #: every question is answered.
    #:
    #: The right value belongs to the embedding model, and the default model is a setting, so
    #: none is shipped. For Qwen3-Embedding-0.6B it is 0.11: fitted on the bundled probes and
    #: again on ~2,000 real conversation turns with 128 labelled questions, where on the half
    #: held out of the fit it kept 24 of 25 answers and silenced 12 of 13 unanswerable
    #: questions. Another model needs its own sweep; ``pytest tests/memory_quality --live``
    #: prints what each threshold keeps and silences on the bundled probes. See
    #: memory/recall/floor.py for what the number means.
    recall_floor_margin: float | None = None

    # --- Project classification (surfaces/cli/project.py::classify). `work_remote_globs`
    # is read by every CLI write from inside a repository, which records the project's
    # classification; the disk walk over code_roots is not built, and `doctor` only names a
    # root that is not a directory. Nothing here identifies the owner -- shipped
    # empty, so a clone of this repository walks and matches nothing until its own owner
    # sets them. ---
    #: Repository roots, comma separated (``~/code,~/work``), for a walk that would read each
    #: project's remote and root; nothing walks them yet. Each entry's ``~`` is expanded
    #: eagerly, like ``data_dir``.
    code_roots: Annotated[list[str], NoDecode] = Field(default_factory=list)
    #: How many directory levels below each root that walk descends looking for a ``.git``.
    code_root_depth: int = Field(default=2, gt=0)
    #: ``fnmatch`` globs, comma separated, a remote's host or whole URL must match for
    #: ``classify`` to call the project ``work`` rather than ``personal``.
    work_remote_globs: Annotated[list[str], NoDecode] = Field(default_factory=list)

    #: Names the owner gave repositories, comma separated (``~/work/api=work-api``), by the
    #: repository's root. The one way two folders with the same name are two projects.
    project_ids: Annotated[dict[str, str], NoDecode] = Field(default_factory=dict)

    #: Filled by settings_for(); private, so no MORGAN_ variable can set what doctor reports.
    _env_files_read: list[EnvFileRead] = PrivateAttr(default_factory=list)

    @property
    def query_prefix(self) -> str:
        """The prefix in effect: the owner's, else the embedding model's from ``_QUERY_PREFIXES``.
        The other backends ask no model and get none. Neither does a configured relevance floor:
        it was fitted on questions sent without one, and a prefix moves the margins it judges."""
        if self.embedding_query_prefix is not None:
            return self.embedding_query_prefix
        if self.embedding_backend != "provider" or self.recall_floor_margin is not None:
            return ""
        model = self.embedding_model.lower().replace(":", "-")
        return next((prefix for name, prefix in _QUERY_PREFIXES.items() if name in model), "")

    @property
    def env_files_read(self) -> list[EnvFileRead]:
        """The ``.env`` files this object was built from, in read order, each with whether it
        was there. Empty for a ``Settings`` built directly, which reads no file."""
        return self._env_files_read

    @field_validator("recall_floor_margin", mode="before")
    @classmethod
    def _empty_means_no_floor(cls, value: object) -> object:
        """``MORGAN_RECALL_FLOOR_MARGIN=`` disables the floor rather than failing to parse.

        Writing a setting's name with nothing after it is how a reader of .env.example turns
        something off. Rejecting that as a malformed float would make an empty value crash
        every command, which is a worse answer than the one the writer plainly intended.
        """
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("code_roots", "work_remote_globs", mode="before")
    @classmethod
    def _split_comma_separated(cls, value: object) -> object:
        """``MORGAN_CODE_ROOTS=~/code,~/work`` -> ``["~/code", "~/work"]``.

        Both fields carry ``NoDecode`` (see the import above): a plain ``list[str]`` field
        would otherwise have its raw env string handed to ``json.loads`` before any validator
        runs, and a comma-separated value is not JSON -- every non-empty setting would fail to
        parse before this function ever saw it. A value that is already a list (constructing
        ``Settings`` directly, as the tests do) passes through unchanged.
        """
        if isinstance(value, str):
            return [p.strip() for p in value.split(",") if p.strip()]
        return value

    @field_validator("project_ids", mode="before")
    @classmethod
    def _split_root_and_name(cls, value: object) -> object:
        """``~/work/api=work-api,~/side/api=side-api`` -> each root's name. The last ``=``
        divides an entry, so a root may contain one."""
        if not isinstance(value, str):
            return value
        named: dict[str, str] = {}
        for entry in filter(None, (part.strip() for part in value.split(","))):
            root, _, name = entry.rpartition("=")
            if not root.strip() or not name.strip():
                raise ValueError("each entry must be ROOT=NAME")
            named[root.strip()] = name.strip()
        return named

    @model_validator(mode="after")
    def _fill_data_dir_defaults(self) -> Settings:
        """Expand ``~`` in data_dir and derive temporal_db_url / snapshot_dir from it when not
        overridden. Also expands ``~`` in each of ``code_roots``, the same way."""
        self.data_dir = str(_expand_path(self.data_dir, "MORGAN_DATA_DIR"))
        if not self.temporal_db_url:
            # as_posix(): the path component of a URL uses forward slashes on every
            # platform. Interpolating the native path mixed separators on Windows.
            self.temporal_db_url = f"sqlite:///{(Path(self.data_dir) / 'morgan.db').as_posix()}"
        self.snapshot_dir = str(
            _expand_path(self.snapshot_dir, "MORGAN_SNAPSHOT_DIR")
            if self.snapshot_dir
            else Path(self.data_dir) / "snapshots"
        )
        self.project_ids = {
            str(_expand_path(root, "MORGAN_PROJECT_IDS")): name
            for root, name in self.project_ids.items()
        }
        self.code_roots = [str(_expand_path(p, "MORGAN_CODE_ROOTS")) for p in self.code_roots]
        return self


def settings_for(surface: Surface) -> Settings:
    """The settings *surface* runs with: its ``.env`` files (``env_files_for``), then the
    environment, and the list of the files it read.

    The one way a process obtains its settings. Each entrypoint calls it once and passes the
    object down; shared code takes the object it is given and never picks a surface. Not
    cached: the working directory and ``XDG_CONFIG_HOME`` are read when it is called.
    """
    files = env_files_for(surface)
    settings = Settings(_env_file=files)
    settings.env_files_read.extend({"path": str(f), "present": f.is_file()} for f in files)
    return settings
