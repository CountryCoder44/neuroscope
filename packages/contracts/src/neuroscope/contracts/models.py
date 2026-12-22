"""Protocols a model implements to be inspected by Monitor and Studio."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Protocol, runtime_checkable

from neuroscope.contracts.layers import FloatArray, LayerInfo, NetworkObservation

#: Maps a layer index to the neuron indices disabled in that layer.
AblationMask = Mapping[int, Collection[int]]


@runtime_checkable
class InspectableModel(Protocol):
    """A model whose layers can be observed without changing it."""

    def layer_info(self) -> tuple[LayerInfo, ...]:
        """Describe the trainable layers in forward order."""
        ...

    def inspect(self, X: FloatArray, y: FloatArray | None = None) -> NetworkObservation:
        """Observe the network on ``X``; include gradients when ``y`` is given.

        Must not modify parameters. Returned arrays must not alias them.
        """
        ...


@runtime_checkable
class AblatableModel(InspectableModel, Protocol):
    """A model that can predict with selected neurons disabled."""

    def predict(
        self, X: FloatArray, *, disabled: AblationMask | None = None
    ) -> FloatArray:
        """Return outputs of shape ``(samples, output_units)``.

        A disabled neuron's post-activation output is replaced by zero for
        this call only. Parameters are never modified, so there is nothing to
        restore afterwards. Unknown layer or neuron indices raise
        ``IndexError``.
        """
        ...
