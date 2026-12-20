"""Finite, model-free-to-inspect SDK boundary for scoped sleep steps."""

from __future__ import annotations

from dataclasses import asdict
from typing import Annotated, Any, Literal, NotRequired, Self, cast

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator, with_config
from typing_extensions import TypedDict

from morgan_brain.providers.structured import StructuredError
from morgan_brain.providers.wire import ProviderRefused, ProviderUnreachable
from morgan_brain.sleep_runner import (
    SleepBacklogOverLimit,
    SleepBacklogUnclaimed,
    SleepRunner,
    SleepStepBusy,
    SleepStepConflict,
    StaleSleepRun,
)

VERSION = "morgan.sleep-step.v1"
SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
MAX_REQUEST_BYTES = 64 * 1024
Identity = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256, pattern=r"\S")
]
RunId = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128, pattern=r"\S")
]
Count = Annotated[int, Field(ge=0)]
Action = Literal["run", "preview", "abandon"]
ErrorCode = Literal[
    "abandoned",
    "apply_required",
    "backlog_over_limit",
    "backlog_unclaimed",
    "busy",
    "invalid_arguments",
    "invalid_model_output",
    "invalid_request",
    "manifest_conflict",
    "not_found",
    "not_pending",
    "operation_failed",
    "provider_refused",
    "provider_unavailable",
    "redacted",
    "request_too_large",
    "stale",
    "step_unavailable",
]
MANIFEST_FIELDS = frozenset({"cap", "event_ids"})
MANIFEST_EXTRAS: dict[str, Any] = {
    "allOf": [
        {
            "if": {"properties": {"action": {"enum": ["preview", "abandon"]}}},
            "then": {"not": {"anyOf": [{"required": [key]} for key in sorted(MANIFEST_FIELDS)]}},
        }
    ]
}


class SleepStepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, json_schema_extra=MANIFEST_EXTRAS)

    schema_version: Literal["morgan.sleep-step.v1"]
    action: Action
    user_id: Identity
    project: Identity
    run_id: RunId
    cap: int | None = Field(default=None, ge=1, le=30)
    event_ids: (
        Annotated[list[Identity], Field(max_length=500, json_schema_extra={"uniqueItems": True})]
        | None
    ) = None

    @model_validator(mode="after")
    def validate_action(self) -> Self:
        if self.action != "run" and self.model_fields_set & MANIFEST_FIELDS:
            raise ValueError("preview and abandon accept no input manifest")
        if self.event_ids is not None and len(self.event_ids) != len(set(self.event_ids)):
            raise ValueError("manifest IDs must be distinct")
        return self


@with_config(ConfigDict(extra="forbid", strict=True))
class SourceOutcomes(TypedDict, total=False):
    saved: Count
    deferred: Count
    excluded: Count
    protected: Count
    no_match: Count
    duplicate: Count
    no_change: Count
    unrepresented: Count


@with_config(ConfigDict(extra="forbid", strict=True))
class Receipt(TypedDict):
    shown: Annotated[int, Field(ge=0, le=30)]
    saved: Count
    deferred: Count
    pending: Count
    excluded: Count
    no_change: Count
    redacted: Literal[False]
    source_outcomes: NotRequired[SourceOutcomes | None]


@with_config(ConfigDict(extra="forbid", strict=True))
class RedactedReceipt(TypedDict):
    shown: Literal[0]
    saved: Literal[0]
    deferred: Literal[0]
    pending: Literal[0]
    excluded: Literal[0]
    no_change: Literal[0]
    redacted: Literal[True]
    source_outcomes: NotRequired[None]


class SleepStepError(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    code: ErrorCode


def _only(forbidden: set[str]) -> dict[str, Any]:
    return {"not": {"anyOf": [{"required": [key]} for key in sorted(forbidden)]}}


COUNTERS = frozenset({"enqueued", "rejected", "duplicates"})


class SleepStepEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal["morgan.sleep-step.v1"] = "morgan.sleep-step.v1"
    status: Literal["ok", "error"]
    error: SleepStepError | None = None
    receipt: Receipt | RedactedReceipt | None = None
    enqueued: Count | None = None
    rejected: Count | None = None
    duplicates: Count | None = None
    abandoned: Literal[True] | None = None

    @model_validator(mode="after")
    def validate_shape(self) -> Self:
        counts_present = sum(v is not None for v in (self.enqueued, self.rejected, self.duplicates))
        if self.status == "error":
            if self.error is None or self.receipt is not None or self.abandoned or counts_present:
                raise ValueError("invalid error envelope")
        elif self.abandoned:
            if self.error is not None or self.receipt is not None or counts_present:
                raise ValueError("invalid abandon envelope")
        elif (
            self.receipt is None
            or self.error is not None
            or counts_present not in (0, 3)
            or (self.receipt["redacted"] and counts_present)
        ):
            raise ValueError("invalid receipt envelope")
        return self

    @classmethod
    def failure(cls, code: ErrorCode) -> Self:
        return cls(status="error", error=SleepStepError(code=code))


def sleep_step_wire_schema() -> dict[str, Any]:
    """Draft 2020-12 schema for raw request and the exclude-none wire response."""
    request = SleepStepRequest.model_json_schema()
    response = SleepStepEnvelope.model_json_schema()
    definitions = response.pop("$defs")
    for key in ("error", "receipt", *COUNTERS, "abandoned"):
        field = response["properties"][key]
        field.pop("default", None)
        if "anyOf" in field:
            options = [shape for shape in field["anyOf"] if shape.get("type") != "null"]
            if len(options) == 1:
                response["properties"][key] = options[0]
            else:
                field["anyOf"] = options
    response["required"] = ["schema_version", "status"]
    response["oneOf"] = [
        {
            "required": ["error"],
            "properties": {"status": {"const": "error"}},
            **_only({"receipt", "abandoned", *COUNTERS}),
        },
        {
            "required": ["abandoned"],
            "properties": {"status": {"const": "ok"}},
            **_only({"receipt", "error", *COUNTERS}),
        },
        {
            "required": ["receipt"],
            "properties": {"status": {"const": "ok"}},
            **_only({"error", "abandoned"}),
        },
    ]
    response["dependentRequired"] = {key: sorted(COUNTERS - {key}) for key in sorted(COUNTERS)}
    response["allOf"] = [
        {
            "if": {
                "required": ["receipt"],
                "properties": {"receipt": {"properties": {"redacted": {"const": True}}}},
            },
            "then": _only(set(COUNTERS)),
        }
    ]
    return {
        "$schema": SCHEMA_DIALECT,
        "title": "Morgan explicit sleep-step wire protocol v1",
        "$defs": {"Request": request, "Response": response, **definitions},
        "oneOf": [{"$ref": "#/$defs/Request"}, {"$ref": "#/$defs/Response"}],
        "x-morgan-transport": {
            "schema_version": VERSION,
            "max_request_bytes": MAX_REQUEST_BYTES,
            "encoding": "utf-8",
            "document": "one JSON document followed by EOF",
            "rejects_duplicate_object_keys": True,
            "rejects_non_finite_constants": True,
            "runtime_normalization": (
                "Runtime trims surrounding whitespace before testing identifier length and"
                " manifest equality. JSON Schema tests raw length and uniqueness, so it may"
                " reject an overlength padded string that runtime accepts or admit two"
                " differently padded identifiers that runtime rejects as duplicates."
            ),
            "runtime_integer_tokens": (
                "JSON Schema integer includes mathematically integral decimals;"
                " runtime strict integers in requests reject decimal/exponent JSON tokens."
            ),
            "apply_actions": ["run", "abandon"],
            "stdout": "one response JSON document; --schema instead prints this schema",
        },
    }


class SleepStep:
    def __init__(self, runner: SleepRunner) -> None:
        self._runner = runner

    async def execute(self, req: SleepStepRequest) -> SleepStepEnvelope:
        scope = (req.user_id, req.project, req.run_id)
        try:
            if req.action == "abandon":
                if await self._runner.abandon_step(*scope):
                    return SleepStepEnvelope(status="ok", abandoned=True)
                return SleepStepEnvelope.failure("not_pending")
            if req.action == "preview":
                receipt = await self._runner.preview(*scope, step_only=True)
                if receipt is None:
                    return SleepStepEnvelope.failure("not_found")
                return SleepStepEnvelope(
                    status="ok", receipt=cast("Receipt | RedactedReceipt", asdict(receipt))
                )
            cap = req.cap or 30
            claim = await self._runner.claim_step(*scope, cap=cap, event_ids=req.event_ids or [])
            if claim.abandoned:
                return SleepStepEnvelope.failure("abandoned")
            prior = await self._runner.preview(*scope, step_only=True)
            if claim.redacted and prior is None:
                return SleepStepEnvelope.failure("redacted")
            receipt = (
                prior
                if prior is not None
                else await self._runner.run(*scope, cap=cap, step_claimed=True)
            )
            if claim.redacted or receipt.redacted:
                return SleepStepEnvelope(
                    status="ok", receipt=cast("Receipt | RedactedReceipt", asdict(receipt))
                )
            return SleepStepEnvelope(
                status="ok",
                receipt=cast("Receipt | RedactedReceipt", asdict(receipt)),
                enqueued=claim.enqueued,
                rejected=claim.rejected,
                duplicates=claim.duplicates,
            )
        except SleepBacklogOverLimit:
            return SleepStepEnvelope.failure("backlog_over_limit")
        except SleepBacklogUnclaimed:
            return SleepStepEnvelope.failure("backlog_unclaimed")
        except SleepStepConflict:
            return SleepStepEnvelope.failure("manifest_conflict")
        except SleepStepBusy:
            return SleepStepEnvelope.failure("busy")
        except StaleSleepRun:
            return SleepStepEnvelope.failure("stale")
        except ProviderUnreachable:
            return SleepStepEnvelope.failure("provider_unavailable")
        except ProviderRefused:
            return SleepStepEnvelope.failure("provider_refused")
        except StructuredError:
            return SleepStepEnvelope.failure("invalid_model_output")
        except Exception:  # noqa: BLE001 - the boundary must never expose provider text
            return SleepStepEnvelope.failure("operation_failed")
