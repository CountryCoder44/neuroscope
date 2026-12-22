"""Turns momentary findings into anomalies with a beginning and an end."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

from neuroscope.contracts import Anomaly, Severity
from neuroscope.monitor.detectors.base import Finding, FindingKey


@dataclass(slots=True)
class _Condition:
    first_epoch: int
    severity: Severity
    last_epoch: int = 0
    streak: int = 0
    clean: int = 0
    event: int | None = None  # Position in AnomalyTracker.events.


class AnomalyTracker:
    """Applies patience before flagging and before declaring recovery.

    Args:
        patience: Epochs a finding must last, by detector name.
        recovery: Consecutive clean diagnostic epochs that end an anomaly.
            More than one prevents a borderline neuron from flickering.
    """

    def __init__(self, patience: Mapping[str, int], recovery: int = 2) -> None:
        """Start with no history."""
        self.events: list[Anomaly] = []
        self._patience = patience
        self._recovery = recovery
        self._conditions: dict[FindingKey, _Condition] = {}

    @property
    def pending(self) -> set[FindingKey]:
        """Conditions that will be flagged if they last."""
        return {
            k
            for k, c in self._conditions.items()
            if c.event is None and c.severity > Severity.INFORMATIONAL
        }

    def update(self, epoch: int, findings: Iterable[Finding]) -> None:
        """Record everything found in one diagnostic epoch.

        Conditions missing from ``findings`` are treated as clean.
        """
        seen = set()
        for finding in findings:
            seen.add(finding.key)
            self._observe(epoch, finding)
        for key in set(self._conditions) - seen:
            self._clear(epoch, key)

    def raise_now(self, epoch: int, batch: int, finding: Finding) -> None:
        """Flag a mid-epoch failure without affecting other conditions."""
        self._observe(epoch, finding, batch)

    def _observe(self, epoch: int, finding: Finding, batch: int | None = None) -> None:
        c = self._conditions.setdefault(
            finding.key, _Condition(epoch, finding.severity)
        )
        c.severity = finding.severity
        if c.last_epoch != epoch:  # A failure can be seen twice in one epoch.
            c.streak += 1
        c.last_epoch = epoch
        c.clean = 0
        if c.event is None:
            if c.streak < self._patience.get(finding.detector, 1):
                return
            c.event = len(self.events)
            self.events.append(self._anomaly(epoch, finding, c, batch))
        else:
            batch = self.events[c.event].batch if batch is None else batch
            self.events[c.event] = self._anomaly(epoch, finding, c, batch)

    def _clear(self, epoch: int, key: FindingKey) -> None:
        c = self._conditions[key]
        c.clean += 1
        if c.event is None:
            del self._conditions[key]
        elif c.clean >= self._recovery:
            self.events[c.event] = replace(self.events[c.event], recovered_epoch=epoch)
            del self._conditions[key]

    @staticmethod
    def _anomaly(
        epoch: int, finding: Finding, condition: _Condition, batch: int | None
    ) -> Anomaly:
        place = "network" if finding.layer is None else f"L{finding.layer}"
        if finding.neuron is not None:
            place += f"-N{finding.neuron}"
        return Anomaly(
            id=f"{finding.detector}-{place}-E{condition.first_epoch}",
            detector=finding.detector,
            severity=finding.severity,
            layer=finding.layer,
            neuron=finding.neuron,
            first_epoch=condition.first_epoch,
            epoch=epoch,
            batch=batch,
            duration=condition.streak,
            observed=finding.observed,
            expected=finding.expected,
            threshold=finding.threshold,
            explanation=finding.explanation,
            contributing_factors=finding.contributing_factors,
            suggested_actions=finding.suggested_actions,
            evidence=finding.evidence,
        )
