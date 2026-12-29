"""Private declaration identity and refusal types; no decision store or disclosure authority."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

_SCOPE_ID = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]


class WithdrawalConflict(ValueError):
    """The private declared-dependency inventory cannot be verified."""


class WithdrawalScope(BaseModel):
    """Explicit deployment and immutable space identity, not an access grant."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )
    deployment: _SCOPE_ID
    space_id: _SCOPE_ID
