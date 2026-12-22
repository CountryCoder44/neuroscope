"""Detects neurons whose output hardly changes from sample to sample."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import Severity
from neuroscope.monitor.detectors.base import Finding, LayerContext


@dataclass(frozen=True, slots=True)
class InactiveNeuronDetector:
    """Flags neurons that give nearly the same output for every sample.

    Variation is the standard deviation divided by the largest absolute
    output, so the test does not depend on the neuron's scale. Mostly-zero
    ReLU neurons are left to the dead neuron detector.
    """

    threshold: float = 0.01
    patience: int = 5
    name: str = "inactive_neuron"

    def detect(self, layer: LayerContext) -> Iterable[Finding]:
        """Return neurons whose relative variation is below the threshold."""
        info, stats = layer.statistics.info, layer.statistics
        if not layer.enough_samples:
            return
        largest = np.maximum(np.abs(stats.activation_min), np.abs(stats.activation_max))
        variation = stats.activation_std / np.where(largest > 0, largest, 1.0)
        found = variation < self.threshold
        if info.activation == "relu":
            found &= stats.zero_fraction < 0.99
        for j in map(int, np.flatnonzero(found)):
            yield Finding(
                detector=self.name,
                layer=info.index,
                neuron=j,
                severity=Severity.REVIEW,
                observed=float(variation[j]),
                expected=f"relative variation of at least {self.threshold:g}",
                threshold=self.threshold,
                explanation=(
                    "This neuron's output is almost the same for every sample (about "
                    f"{stats.activation_mean[j]:.3g}). It tells the next layer nothing "
                    "about the input and acts like an extra bias."
                ),
                contributing_factors=(
                    "Its incoming weights are close to zero",
                    "Its bias is much larger than its weighted inputs",
                    "It is saturated at one limit",
                ),
                suggested_actions=(
                    "Check its incoming weights and bias",
                    "Disable it in an ablation experiment to see whether it matters",
                    "If it does not, consider a smaller layer",
                ),
                evidence={
                    "relative_variation": float(variation[j]),
                    "activation_mean": float(stats.activation_mean[j]),
                    "activation_std": float(stats.activation_std[j]),
                    "incoming_weight_norm": float(stats.incoming_weight_norm[j]),
                },
            )
