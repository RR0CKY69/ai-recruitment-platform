"""Shared capability status contract used by every ML module and the API."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class CapabilityState(str, Enum):
    """Honest availability states; never inferred from optimistic assumptions."""

    AVAILABLE = "available"
    EXPERIMENTAL = "experimental"
    TRAINABLE = "trainable"
    NOT_TRAINED = "not_trained"
    BLOCKED_INSUFFICIENT_DATA = "blocked_insufficient_data"
    UNAVAILABLE_DEPENDENCY = "unavailable_dependency"
    UNAVAILABLE_MODEL = "unavailable_model"
    UNAVAILABLE_INTEGRITY = "unavailable_integrity"


class CapabilityUnavailable(RuntimeError):
    """Raised when a capability cannot legally produce an output right now."""

    def __init__(self, capability: str, reason: str) -> None:
        super().__init__(f"{capability} is unavailable: {reason}")
        self.capability = capability
        self.reason = reason


@dataclass(frozen=True)
class CapabilityStatus:
    """Machine-readable description of one capability's readiness."""

    key: str
    name: str
    purpose: str
    method: str
    state: CapabilityState
    trained: bool
    evaluated: bool
    integration: str
    limitations: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["state"] = self.state.value
        return payload
