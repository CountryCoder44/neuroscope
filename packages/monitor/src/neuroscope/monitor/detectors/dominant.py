"""Detects a neuron that supplies most of a layer's signal."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import Severity
from neuroscope.monitor.detectors.base import Finding, LayerContext


@dataclass(frozen=True, slots=True)
class DominantNeuronDetector:
    """Flags a neuron that provides more than ``threshold`` of its layer's output.

    A neuron's contribution is its mean absolute activation times the sum of
    its absolute outgoing weights: how much it moves the next layer's weighted
    sums, ignoring sign. Layers with fewer than ``min_units`` neurons are
    skipped, since a large share is expected there.
    """

    threshold: float = 0.5
    min_units: int = 4
    patience: int = 5
    name: str = "dominant_neuron"

    def detect(self, layer: LayerContext) -> Iterable[Finding]:
        """Return the neuron above the threshold, if there is one."""
        info, outgoing = layer.statistics.info, layer.observation.outgoing_weights
        if outgoing is None or info.units < self.min_units or not layer.enough_samples:
            return
        a = np.abs(layer.observation.activations)
        w = np.abs(outgoing)
        if not (np.isfinite(a).all() and np.isfinite(w).all()):
            return
        # Dividing by the largest value first keeps huge products finite.
        contribution = (a / (a.max() or 1.0)).mean(axis=0) * (w / (w.max() or 1.0)).sum(
            axis=1
        )
        total = float(contribution.sum())
        if total == 0:
            return
        j = int(np.argmax(contribution))
        share = float(contribution[j]) / total
        if share <= self.threshold:
            return
        yield Finding(
            detector=self.name,
            layer=info.index,
            neuron=j,
            severity=Severity.REVIEW,
            observed=share,
            expected=f"at most {self.threshold:.0%} of the layer's output",
            threshold=self.threshold,
            explanation=(
                f"This neuron supplies {share:.0%} of the signal this layer sends "
                f"onward. An equal share would be {1 / info.units:.0%}. The network "
                "may depend heavily on it."
            ),
            contributing_factors=(
                "It learned a feature that separates the classes well",
                "Many other neurons in the layer are dead or barely active",
                "Its weights grew much faster than the others'",
            ),
            suggested_actions=(
                "Disable it in an ablation experiment to measure the dependence",
                "Check the rest of the layer for dead neurons",
                "Lower the learning rate if its weights are still growing",
            ),
            evidence={
                "share": share,
                "equal_share": 1 / info.units,
                "outgoing_weight_norm": float(layer.statistics.outgoing_weight_norm[j]),
            },
        )
