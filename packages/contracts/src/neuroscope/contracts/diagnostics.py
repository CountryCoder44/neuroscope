"""Diagnostic vocabulary shared by Monitor and its consumers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import NamedTuple


class Severity(IntEnum):
    """How urgently an anomaly deserves attention. Values are ordered."""

    INFORMATIONAL = 1
    REVIEW = 2
    WARNING = 3
    HIGH = 4
    CRITICAL = 5


class HealthState(StrEnum):
    """Diagnostic state of a neuron or layer.

    ``MONITORING`` means a condition is present but has not yet lasted long
    enough to be flagged.
    """

    INSUFFICIENT_DATA = "insufficient_data"
    HEALTHY = "healthy"
    MONITORING = "monitoring"
    FLAGGED = "flagged"
    RECOVERED = "recovered"


class NeuronRef(NamedTuple):
    """Zero-based address of a neuron."""

    layer: int
    neuron: int


@dataclass(frozen=True, slots=True)
class Anomaly:
    """A statistical condition that met a detector's criteria.

    An anomaly is evidence worth examining, not proof of a defect.
    ``layer`` is ``None`` for network-wide anomalies and ``neuron`` is ``None``
    for layer-wide ones. ``duration`` counts consecutive diagnostic epochs in
    which the condition held. ``recovered_epoch`` is set once it clears.
    """

    id: str
    detector: str
    severity: Severity
    layer: int | None
    neuron: int | None
    first_epoch: int
    epoch: int
    duration: int
    observed: float
    expected: str
    threshold: float
    explanation: str
    batch: int | None = None
    contributing_factors: tuple[str, ...] = ()
    suggested_actions: tuple[str, ...] = ()
    evidence: Mapping[str, float] = field(default_factory=dict)
    recovered_epoch: int | None = None

    @property
    def active(self) -> bool:
        """Whether the condition still held at the last diagnostic epoch."""
        return self.recovered_epoch is None
