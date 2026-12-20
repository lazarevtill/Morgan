"""Finite, model-free-to-inspect SDK boundary for scoped sleep steps."""

from __future__ import annotations

from dataclasses import asdict
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from morgan_brain.providers.structured import StructuredError
from morgan_brain.providers.wire import ProviderRefused, ProviderUnreachable
from morgan_brain.sleep_runner import SleepRunner, SleepStepBusy, SleepStepConflict, StaleSleepRun

Identity = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]


class SleepStepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal["morgan.sleep-step.v1"]
    action: Literal["run", "preview"]
    user_id: Identity
    project: Identity
    run_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
    cap: int | None = Field(default=None, ge=1, le=30)
    event_ids: list[Identity] | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def validate_action(self) -> Self:
        if self.action == "preview" and self.model_fields_set & {"cap", "event_ids"}:
            raise ValueError("preview accepts no input manifest")
        if self.event_ids is not None and len(self.event_ids) != len(set(self.event_ids)):
            raise ValueError("manifest IDs must be distinct")
        return self


class SleepStepError(BaseModel):
    code: str


class SleepStepEnvelope(BaseModel):
    schema_version: Literal["morgan.sleep-step.v1"] = "morgan.sleep-step.v1"
    status: Literal["ok", "error"]
    error: SleepStepError | None = None
    receipt: dict[str, object] | None = None
    enqueued: int | None = None
    rejected: int | None = None
    duplicates: int | None = None

    @classmethod
    def failure(cls, code: str) -> Self:
        return cls(status="error", error=SleepStepError(code=code))


class SleepStep:
    def __init__(self, runner: SleepRunner) -> None:
        self._runner = runner

    async def execute(self, req: SleepStepRequest) -> SleepStepEnvelope:
        scope = (req.user_id, req.project, req.run_id)
        try:
            if req.action == "preview":
                receipt = await self._runner.preview(*scope, step_only=True)
                if receipt is None:
                    return SleepStepEnvelope.failure("not_found")
                return SleepStepEnvelope(status="ok", receipt=asdict(receipt))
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
                return SleepStepEnvelope(status="ok", receipt=asdict(receipt))
            return SleepStepEnvelope(
                status="ok",
                receipt=asdict(receipt),
                enqueued=claim.enqueued,
                rejected=claim.rejected,
                duplicates=claim.duplicates,
            )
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
