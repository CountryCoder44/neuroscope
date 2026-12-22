"""Detects neurons whose weights are far larger than their peers'."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import FloatArray, Severity
from neuroscope.monitor.detectors.base import Finding, LayerContext


def modified_z_scores(values: FloatArray) -> FloatArray:
    """Score each value's distance from the median (Iglewicz & Hoaglin, 1993).

    ``0.6745 * (x - median) / MAD``. The median and the median absolute
    deviation barely move when a few values are extreme, unlike the mean and
    standard deviation, so an outlier cannot hide itself. The constant makes
    scores comparable to ordinary z-scores for normal data.

    If more than half the values are identical, MAD is zero; the mean absolute
    deviation is used instead. If all are identical, every score is zero.
    """
    deviation = values - np.median(values)
    mad = float(np.median(np.abs(deviation)))
    if mad > 0:
        return 0.6745 * deviation / mad
    mean_ad = float(np.mean(np.abs(deviation)))
    if mean_ad > 0:
        return deviation / (1.253314 * mean_ad)
    return np.zeros_like(values)


@dataclass(frozen=True, slots=True)
class WeightOutlierDetector:
    """Flags unusually large incoming or outgoing weight norms in a layer.

    A neuron must exceed both the robust score and ``min_ratio`` times the
    layer median. The second test prevents alerts in layers whose weights are
    so uniform that tiny differences score highly. Layers with fewer than
    ``min_units`` neurons are skipped: they have too few peers to compare.
    """

    threshold: float = 3.5
    min_ratio: float = 2.0
    min_units: int = 6
    patience: int = 3
    name: str = "weight_outlier"

    def detect(self, layer: LayerContext) -> Iterable[Finding]:
        """Return neurons whose weight norms stand out from their layer."""
        stats = layer.statistics
        if stats.info.units < self.min_units:
            return
        norms = {
            "incoming": stats.incoming_weight_norm,
            "outgoing": stats.outgoing_weight_norm,
        }
        worst: dict[int, tuple[float, str, float, float]] = {}
        for direction, values in norms.items():
            if not np.isfinite(values).all():
                continue
            median = float(np.median(values))
            scores = modified_z_scores(values)
            outliers = (scores > self.threshold) & (values > self.min_ratio * median)
            for j in map(int, np.flatnonzero(outliers)):
                candidate = (float(scores[j]), direction, float(values[j]), median)
                worst[j] = max(worst.get(j, candidate), candidate)
        for j, (score, direction, value, median) in worst.items():
            yield self._finding(stats.info.index, j, score, direction, value, median)

    def _finding(
        self,
        layer: int,
        neuron: int,
        score: float,
        direction: str,
        value: float,
        median: float,
    ) -> Finding:
        return Finding(
            detector=self.name,
            layer=layer,
            neuron=neuron,
            severity=Severity.REVIEW,
            observed=score,
            expected=f"robust score of at most {self.threshold:g} within the layer",
            threshold=self.threshold,
            explanation=(
                f"This neuron's {direction} weight norm is {value:.3g}, while the "
                f"layer median is {median:.3g} (robust score {score:.1f}). "
                "It may have learned an important feature, or its weights may be "
                "growing out of control."
            ),
            contributing_factors=(
                "The neuron represents a feature the network relies on",
                "A high learning rate caused large updates",
                "Input features have very different scales",
            ),
            suggested_actions=(
                "Check whether the norm is still growing in the neuron's history",
                "Normalize the input features",
                "If it keeps growing, lower the learning rate or clip gradients",
            ),
            evidence={
                f"{direction}_weight_norm": value,
                "layer_median": median,
                "robust_score": score,
            },
        )
