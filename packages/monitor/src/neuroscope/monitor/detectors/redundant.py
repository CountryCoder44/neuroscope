"""Detects neurons in one layer that respond almost identically."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import FloatArray, Severity
from neuroscope.monitor.detectors.base import Finding, LayerContext


@dataclass(frozen=True, slots=True)
class RedundantNeuronDetector:
    """Flags neurons strongly correlated with another neuron in their layer.

    A correlation of 1 means one output is a scaled and shifted copy of the
    other, so the next layer could work with just one of them. A correlation
    of -1 is the same with the sign reversed. Nearly constant and
    almost-always-zero neurons are excluded: their correlation is undefined,
    mostly noise, or based on a handful of samples.

    Overlap is normal in networks that work well, so this is informational.
    """

    threshold: float = 0.98
    min_variation: float = 0.01
    patience: int = 5
    name: str = "redundant_neuron"

    def detect(self, layer: LayerContext) -> Iterable[Finding]:
        """Return each neuron that has a near-duplicate, with its closest match."""
        stats, a = layer.statistics, layer.observation.activations
        if not layer.enough_samples or not np.isfinite(a).all():
            return
        # Correlation ignores scale, and scaling first keeps huge values from
        # overflowing when they are squared.
        largest = np.abs(a).max(axis=0)
        a = a / np.where(largest > 0, largest, 1.0)
        varied = a.std(axis=0) > self.min_variation
        usable = np.flatnonzero(varied & (np.mean(a == 0, axis=0) < 0.99))
        if len(usable) < 2:
            return
        r: FloatArray = np.atleast_2d(np.corrcoef(a[:, usable], rowvar=False))
        np.fill_diagonal(r, 0.0)
        closest = np.abs(r).argmax(axis=1)
        for position, match in enumerate(closest):
            value = float(r[position, match])
            if abs(value) < self.threshold:
                continue
            neuron, partner = int(usable[position]), int(usable[match])
            yield Finding(
                detector=self.name,
                layer=stats.info.index,
                neuron=neuron,
                severity=Severity.INFORMATIONAL,
                observed=abs(value),
                expected=f"absolute correlation below {self.threshold:g}",
                threshold=self.threshold,
                explanation=(
                    f"This neuron's output closely follows neuron {partner} in the "
                    f"same layer (correlation {value:.3f}). They may be doing the same "
                    "job. This is common and usually harmless."
                ),
                contributing_factors=(
                    "The layer has more neurons than the task needs",
                    "Both neurons learned the same strong feature",
                ),
                suggested_actions=(
                    "Disable one of the two in an ablation experiment, then both",
                    "If the network is accurate, consider a smaller layer",
                ),
                evidence={"correlation": value, "closest_neuron": partner},
            )
