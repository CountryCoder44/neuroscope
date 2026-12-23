"""Which neurons the network diagram draws, and where."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import HealthState, LayerObservation, NeuronRef
from neuroscope.monitor import NeuronHealth

MAX_PER_LAYER = 16


@dataclass(frozen=True, slots=True)
class FixedView:
    """Neurons and scales to keep the same while a diagram changes over time.

    ``largest`` holds the top of each scale: ``edge`` for line widths, and one
    entry for each value view, such as ``Activation``.
    """

    neurons: tuple[tuple[int, ...], ...]
    largest: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class Column:
    """The neurons drawn for one layer."""

    x: float
    neurons: list[int]

    def y(self, position: int) -> float:
        """Return the height of the neuron at this position, centered on zero."""
        return (len(self.neurons) - 1) / 2 - position


def visible_neurons(
    layer: LayerObservation,
    health: Mapping[NeuronRef, NeuronHealth],
    selected: NeuronRef | None = None,
    limit: int = MAX_PER_LAYER,
) -> list[int]:
    """Choose which neurons of a large layer to draw.

    The selected neuron and flagged neurons come first, then those with the
    largest incoming weights.
    """
    if layer.info.units <= limit:
        return list(range(layer.info.units))
    norms = np.linalg.norm(np.nan_to_num(layer.weights), axis=0)

    def rank(j: int) -> tuple[bool, bool, float]:
        ref = NeuronRef(layer.info.index, j)
        state = health.get(ref)
        flagged = state is not None and state.state is HealthState.FLAGGED
        return ref == selected, flagged, float(norms[j])

    return sorted(sorted(range(layer.info.units), key=rank, reverse=True)[:limit])
