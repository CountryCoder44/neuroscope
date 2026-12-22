"""Detects neurons that keep changing sharply from epoch to epoch."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import FloatArray, Severity
from neuroscope.monitor.detectors.base import Finding, LayerContext
from neuroscope.monitor.statistics import LayerStatistics


@dataclass(frozen=True, slots=True)
class UnstableNeuronDetector:
    """Flags neurons whose typical change between diagnostic epochs is large.

    Each measure is the median change over the last ``window`` snapshots, so
    one jump is not enough:

    * activation: change in mean output, in standard deviations of the output
    * weight: distance the weights moved, relative to their size
    * gradient: change in gradient size, in factors of ten
    """

    activation_threshold: float = 0.25
    weight_threshold: float = 0.2
    gradient_threshold: float = 1.0
    window: int = 10
    patience: int = 5
    name: str = "unstable_neuron"

    def detect(self, layer: LayerContext) -> Iterable[Finding]:
        """Return neurons above any threshold, reporting the worst measure."""
        recent = [*layer.earlier, layer.statistics][-self.window :]
        if len(recent) < self.window:
            return
        measures = {
            "weights": (_weight_change(recent), self.weight_threshold),
            "gradient": (_gradient_change(recent), self.gradient_threshold),
        }
        if layer.enough_samples:
            change = _activation_change(recent)
            measures["activation"] = (change, self.activation_threshold)
        # NaN means that a measure does not apply to a neuron.
        names = list(measures)
        excess = np.stack([np.nan_to_num(v / t) for v, t in measures.values()])
        for j in map(int, np.flatnonzero(excess.max(axis=0) > 1)):
            worst = names[int(np.argmax(excess[:, j]))]
            values, threshold = measures[worst]
            yield Finding(
                detector=self.name,
                layer=layer.statistics.info.index,
                neuron=j,
                severity=Severity.REVIEW,
                observed=float(values[j]),
                expected=f"a typical {worst} change of at most {threshold:g}",
                threshold=threshold,
                explanation=_explain(worst, float(values[j])),
                contributing_factors=(
                    "The learning rate is too high",
                    "Batches are small, so gradients are noisy",
                    "The neuron switches between active and inactive",
                ),
                suggested_actions=(
                    "Lower the learning rate",
                    "Use larger batches or gradient clipping",
                    "Check whether the loss is also jumping",
                ),
                evidence={
                    f"typical_{name}_change": float(measures[name][0][j])
                    for name in names
                },
            )


def _explain(measure: str, value: float) -> str:
    amount = {
        "weights": f"Its weights typically move by {value:.0%} of their size",
        "gradient": f"Its gradient typically changes by a factor of {10**value:.3g}",
        "activation": (
            f"Its average output typically shifts by {value:.2g} standard deviations"
        ),
    }[measure]
    return (
        f"This neuron keeps changing sharply. {amount} between diagnostic epochs, so "
        "later layers cannot rely on it."
    )


def _stack(recent: Sequence[LayerStatistics], name: str) -> FloatArray:
    return np.stack([getattr(s, name) for s in recent])


def _weight_change(recent: Sequence[LayerStatistics]) -> FloatArray:
    size = _stack(recent, "incoming_weight_norm")
    moved = _stack(recent, "weight_change")
    ratio = np.divide(moved, size, out=np.full_like(size, np.nan), where=size > 0)
    result: FloatArray = np.median(ratio, axis=0)
    return result


def _gradient_change(recent: Sequence[LayerStatistics]) -> FloatArray:
    """Return NaN for neurons with a zero gradient, whose ratio is undefined."""
    size = _stack(recent, "parameter_gradient_norm")
    usable = np.isfinite(size) & (size > 0)
    logs = np.log10(size, out=np.full_like(size, np.nan), where=usable)
    result: FloatArray = np.median(np.abs(np.diff(logs, axis=0)), axis=0)
    return result


def _activation_change(recent: Sequence[LayerStatistics]) -> FloatArray:
    """Return NaN for nearly constant neurons, which have no scale to compare with."""
    mean, std = _stack(recent, "activation_mean"), _stack(recent, "activation_std")
    spread = np.median(std, axis=0)
    varied = spread > 0.01 * np.abs(mean).max(axis=0)
    with np.errstate(invalid="ignore", over="ignore"):
        change = np.median(np.abs(np.diff(mean, axis=0)), axis=0)
    result: FloatArray = np.divide(
        change, spread, out=np.full_like(spread, np.nan), where=varied
    )
    return result
