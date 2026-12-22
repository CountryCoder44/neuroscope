"""Detects sigmoid and tanh neurons stuck near their limits."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import Severity
from neuroscope.monitor.detectors.base import Finding, LayerContext

_MIDPOINT = {"sigmoid": 0.5, "tanh": 0.0}


@dataclass(frozen=True, slots=True)
class SaturatedNeuronDetector:
    """Flags hidden sigmoid and tanh neurons that stay near a limit.

    The curve is almost flat there, so the neuron passes back very little
    gradient. Output neurons are skipped: a confident, correct classifier is
    supposed to output values near 0 and 1.
    """

    threshold: float = 0.95
    patience: int = 5
    name: str = "saturated_neuron"

    def detect(self, layer: LayerContext) -> Iterable[Finding]:
        """Return neurons at or above the saturation threshold."""
        info, stats = layer.statistics.info, layer.statistics
        if info.activation not in _MIDPOINT or info.is_output:
            return
        if not layer.enough_samples:
            return
        upper = (layer.observation.activations > _MIDPOINT[info.activation]).mean(0)
        for j in map(int, np.flatnonzero(stats.saturation_fraction >= self.threshold)):
            share = float(stats.saturation_fraction[j])
            stuck = upper[j] in (0.0, 1.0)
            yield Finding(
                detector=self.name,
                layer=info.index,
                neuron=j,
                severity=Severity.WARNING if stuck else Severity.REVIEW,
                observed=share,
                expected=f"near a limit on fewer than {self.threshold:.0%} of samples",
                threshold=self.threshold,
                explanation=(
                    f"This {info.activation} neuron was near one of its limits for "
                    f"{share:.1%} of the diagnostic sample, where its slope is almost "
                    "zero and it learns very slowly. "
                    + (
                        "It is always at the same limit, so it carries almost no "
                        "information."
                        if stuck
                        else "It uses both limits, so it may be working as a useful "
                        "on/off switch."
                    )
                ),
                contributing_factors=(
                    "Large incoming weights or a large bias",
                    "Input features are not normalized",
                    "A high learning rate caused large updates",
                ),
                suggested_actions=(
                    "Normalize the input features",
                    "Use Xavier initialization and a lower learning rate",
                    "Try ReLU or Leaky ReLU in hidden layers",
                ),
                evidence={
                    "saturation_fraction": share,
                    "share_near_upper_half": float(upper[j]),
                    "incoming_weight_norm": float(stats.incoming_weight_norm[j]),
                    "bias": float(stats.bias[j]),
                },
            )
