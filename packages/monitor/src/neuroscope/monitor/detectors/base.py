"""The interface every anomaly detector implements."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import NamedTuple, Protocol

from neuroscope.contracts import LayerObservation, Severity
from neuroscope.monitor.statistics import LayerStatistics


class FindingKey(NamedTuple):
    """Identifies a condition across epochs."""

    detector: str
    layer: int | None
    neuron: int | None


@dataclass(frozen=True, slots=True)
class Finding:
    """A condition that holds right now.

    It becomes an :class:`~neuroscope.contracts.Anomaly` only after lasting for
    the detector's ``patience``. See ``Anomaly`` for the shared fields.
    """

    detector: str
    layer: int | None
    neuron: int | None
    severity: Severity
    observed: float
    expected: str
    threshold: float
    explanation: str
    contributing_factors: tuple[str, ...] = ()
    suggested_actions: tuple[str, ...] = ()
    evidence: Mapping[str, float] = field(default_factory=dict)

    @property
    def key(self) -> FindingKey:
        """The identity of this condition across epochs."""
        return FindingKey(self.detector, self.layer, self.neuron)


@dataclass(frozen=True, slots=True)
class LayerContext:
    """What a detector sees of one layer.

    ``enough_samples`` is false when the diagnostic sample is too small to
    support conclusions about activations.

    ``network`` holds this epoch's statistics for every layer, in forward
    order. ``earlier`` holds this layer's statistics at recent diagnostic
    epochs, oldest first, without the current one.
    """

    observation: LayerObservation
    statistics: LayerStatistics
    enough_samples: bool
    network: tuple[LayerStatistics, ...] = ()
    earlier: tuple[LayerStatistics, ...] = ()


class Detector(Protocol):
    """Examines one layer at one epoch.

    Detectors keep no state. The tracker handles persistence and recovery.
    """

    @property
    def name(self) -> str:
        """Stable identifier, such as ``"dead_neuron"``."""
        ...

    @property
    def patience(self) -> int:
        """Consecutive diagnostic epochs before a finding is flagged."""
        ...

    def detect(self, layer: LayerContext) -> Iterable[Finding]:
        """Return the conditions that hold in this layer now."""
        ...
