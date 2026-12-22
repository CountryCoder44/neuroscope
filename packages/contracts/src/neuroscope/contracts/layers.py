"""Framework-neutral descriptions of a network and what it computed.

Conventions used by every package:

* Rows are samples. Activations have shape ``(samples, units)``.
* Weights have shape ``(inputs, units)``, so column ``j`` holds the incoming
  weights of neuron ``j`` and ``z = X @ W + b``.
* Layer and neuron indices are zero-based. Layer 0 is the first trainable
  layer; the input features are not a layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class LayerInfo:
    """Static description of one trainable layer."""

    index: int
    name: str
    inputs: int
    units: int
    activation: str
    is_output: bool = False


@dataclass(frozen=True, slots=True)
class LayerObservation:
    """Raw arrays for one layer, computed on one fixed set of samples.

    Attributes:
        info: The layer being described.
        activations: Post-activation outputs, ``(samples, units)``.
        weights: Incoming weights, ``(inputs, units)``.
        biases: Biases, ``(units,)``.
        outgoing_weights: The next layer's weights, ``(units, next_units)``,
            or ``None`` for the output layer.
        activation_gradients: ``(samples, units)``. Row ``i`` is the gradient
            of sample ``i``'s own loss with respect to the activations, so its
            scale does not depend on the number of samples.
        weight_gradients: Gradient of the mean loss, same shape as weights.
        bias_gradients: Gradient of the mean loss, same shape as biases.

    Gradients are ``None`` when the observation was made without targets.
    """

    info: LayerInfo
    activations: FloatArray
    weights: FloatArray
    biases: FloatArray
    outgoing_weights: FloatArray | None = None
    activation_gradients: FloatArray | None = None
    weight_gradients: FloatArray | None = None
    bias_gradients: FloatArray | None = None


@dataclass(frozen=True, slots=True)
class NetworkObservation:
    """Observations of every layer for the same samples, in layer order."""

    layers: tuple[LayerObservation, ...]
    loss: float | None = None

    @property
    def outputs(self) -> FloatArray:
        """Network predictions: the activations of the last layer."""
        return self.layers[-1].activations
