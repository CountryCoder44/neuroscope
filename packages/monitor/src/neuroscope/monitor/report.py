"""A readable summary of what Monitor found."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from neuroscope.contracts import Anomaly, HealthState, NeuronRef, Severity


@dataclass(frozen=True, slots=True)
class NeuronHealth:
    """A neuron's state and the worst severity among its active anomalies.

    Informational anomalies do not make a neuron flagged. They describe
    something unusual in a neuron that is otherwise healthy.
    """

    state: HealthState
    severity: Severity | None = None


@dataclass(frozen=True, slots=True)
class DiagnosticReport:
    """Monitor's conclusions at one moment.

    ``anomalies`` includes recovered events, in order of detection.
    """

    epoch: int
    health: dict[NeuronRef, NeuronHealth]
    anomalies: tuple[Anomaly, ...]

    @property
    def active(self) -> tuple[Anomaly, ...]:
        """Anomalies that have not recovered, most severe first."""
        found = [a for a in self.anomalies if a.active]
        return tuple(sorted(found, key=lambda a: -a.severity))

    def flagged_neurons(self) -> tuple[NeuronRef, ...]:
        """Unique neurons with an active anomaly of REVIEW severity or higher."""
        return tuple(
            ref for ref, h in self.health.items() if h.state is HealthState.FLAGGED
        )

    def for_neuron(self, ref: NeuronRef) -> tuple[Anomaly, ...]:
        """Every anomaly event of one neuron, including recovered ones."""
        return tuple(a for a in self.anomalies if (a.layer, a.neuron) == ref)

    def summary(self) -> str:
        """Describe the findings in plain text."""
        if not self.health:
            return "No diagnostic data has been collected."
        states = Counter(h.state for h in self.health.values())
        counts = ", ".join(
            f"{states[s]} {s.value.replace('_', ' ')}" for s in HealthState if states[s]
        )
        lines = [
            f"Epoch {self.epoch}: {len(self.health)} neurons ({counts})",
            f"Anomaly events: {len(self.active)} active, {len(self.anomalies)} total",
        ]
        notes = [a for a in self.active if a.severity is Severity.INFORMATIONAL]
        for a in self.active[: len(self.active) - len(notes)]:
            where = "Network" if a.layer is None else f"Layer {a.layer}"
            if a.neuron is not None:
                where += f", neuron {a.neuron}"
            lines.append(
                f"[{a.severity.name}] {where}: {a.detector} since epoch "
                f"{a.first_epoch}. {a.explanation}"
            )
        if notes:
            lines.append(f"[INFORMATIONAL] {len(notes)} notes; see report.active")
        return "\n".join(lines)
