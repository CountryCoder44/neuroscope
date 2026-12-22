"""Detects ReLU neurons that almost never activate."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import Severity
from neuroscope.monitor.detectors.base import Finding, LayerContext


@dataclass(frozen=True, slots=True)
class DeadNeuronDetector:
    """Flags ReLU neurons whose output is zero for almost every sample.

    ReLU's gradient is zero wherever its output is zero, so a neuron that is
    zero for all data receives no gradient and cannot recover by itself.
    Other activations are skipped: a zero output does not stop them learning.
    """

    threshold: float = 0.99
    patience: int = 5
    name: str = "dead_neuron"

    def detect(self, layer: LayerContext) -> Iterable[Finding]:
        """Return neurons at or above the zero-output threshold."""
        info, stats = layer.statistics.info, layer.statistics
        if info.activation != "relu" or not layer.enough_samples:
            return
        for j in np.flatnonzero(stats.zero_fraction >= self.threshold):
            zero = float(stats.zero_fraction[j])
            always = zero == 1.0
            yield Finding(
                detector=self.name,
                layer=info.index,
                neuron=int(j),
                severity=Severity.WARNING if always else Severity.REVIEW,
                observed=zero,
                expected=f"zero output on fewer than {self.threshold:.0%} of samples",
                threshold=self.threshold,
                explanation=(
                    f"This ReLU neuron output zero for {zero:.1%} of the diagnostic "
                    "sample. "
                    + (
                        "With no positive input it receives no gradient on these "
                        "samples, so gradient descent is unlikely to revive it."
                        if always
                        else "It still responds to a few samples, so it may be a "
                        "specialized feature detector rather than a dead neuron."
                    )
                ),
                contributing_factors=(
                    "A large negative bias keeps the weighted sum below zero",
                    "A high learning rate pushed the weights past a useful region",
                    "Input features are not normalized",
                ),
                suggested_actions=(
                    "Lower the learning rate and retrain",
                    "Use Leaky ReLU, which keeps a small gradient below zero",
                    "Check the bias initialization and input scaling",
                    "If performance is good, consider a smaller layer",
                ),
                evidence={
                    "zero_fraction": zero,
                    "activation_max": float(stats.activation_max[j]),
                    "bias": float(stats.bias[j]),
                    "parameter_gradient_norm": float(stats.parameter_gradient_norm[j]),
                },
            )
