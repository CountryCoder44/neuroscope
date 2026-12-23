"""Forward propagation and backpropagation.

For layer ``l`` with input ``A[l-1]``::

    Z[l] = A[l-1] @ W[l] + b[l]          forward
    A[l] = f(Z[l])

    D[l] = dL/dZ[l]                      backward, from the last layer
    dL/dA[l-1] = D[l] @ W[l].T
    D[l-1] = dL/dA[l-1] * f'(Z[l-1])
    dL/dW[l] = A[l-1].T @ D[l] / n
    dL/db[l] = mean of D[l] over samples
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from neuroscope.contracts import AblationMask, FloatArray
from neuroscope.core.activations import ACTIVATIONS, get_activation

if TYPE_CHECKING:
    from neuroscope.core.network import Network


@dataclass(frozen=True, slots=True)
class Gradients:
    """Results of one forward and backward pass.

    Parameter gradients are of the mean loss. ``activation_gradients`` hold one
    row per sample, each the gradient of that sample's own loss.
    """

    loss: float
    weights: list[FloatArray]
    biases: list[FloatArray]
    activations: list[FloatArray]
    activation_gradients: list[FloatArray]

    @property
    def parameters(self) -> list[FloatArray]:
        """Gradients ordered to match ``Network.parameters``."""
        return [g for pair in zip(self.weights, self.biases, strict=True) for g in pair]

    @property
    def finite(self) -> bool:
        """Whether every parameter gradient is finite."""
        return all(bool(np.isfinite(g).all()) for g in self.parameters)


def forward(
    network: Network, X: FloatArray, disabled: AblationMask | None = None
) -> tuple[list[FloatArray], list[FloatArray]]:
    """Return every layer's pre-activations and activations.

    Overflow is allowed to produce infinities or NaN, which callers detect,
    rather than raising NumPy warnings.
    """
    masks = _validated_mask(network, disabled)
    pre_activations, activations = [], []
    a = X
    with np.errstate(over="ignore", invalid="ignore"):
        for i, layer in enumerate(network.layers):
            z = a @ network.weights[i] + network.biases[i]
            a = get_activation(layer.activation).function(z)
            if i in masks:
                a[:, masks[i]] = 0.0
            pre_activations.append(z)
            activations.append(a)
    return pre_activations, activations


def backward(network: Network, X: FloatArray, y: FloatArray) -> Gradients:
    """Compute the loss and all gradients for one batch."""
    zs, activations = forward(network, X)
    n, last = len(X), len(network.layers) - 1
    weight_grads: list[FloatArray] = []
    bias_grads: list[FloatArray] = []
    with np.errstate(over="ignore", invalid="ignore"):
        loss = network.loss.from_output(y, zs[last], activations[last])
        delta = network.loss.output_delta(
            y,
            zs[last],
            activations[last],
            get_activation(network.layers[last].activation),
        )
        activation_grads = [network.loss.gradient(y, activations[last])]
        for i in range(last, -1, -1):
            inputs = activations[i - 1] if i else X
            weight_grads.append(inputs.T @ delta / n)
            bias_grads.append(delta.mean(axis=0))
            if i:
                upstream = delta @ network.weights[i].T
                activation_grads.append(upstream)
                f = ACTIVATIONS[network.layers[i - 1].activation]
                delta = upstream * f.derivative(zs[i - 1], activations[i - 1])
    return Gradients(
        loss=loss,
        weights=weight_grads[::-1],
        biases=bias_grads[::-1],
        activations=activations,
        activation_gradients=activation_grads[::-1],
    )


def _validated_mask(
    network: Network, disabled: AblationMask | None
) -> dict[int, list[int]]:
    masks: dict[int, list[int]] = {}
    for layer, neurons in (disabled or {}).items():
        if not 0 <= layer < len(network.layers):
            raise IndexError(f"Layer {layer} does not exist.")
        units = network.layers[layer].units
        for neuron in neurons:
            if not 0 <= neuron < units:
                raise IndexError(f"Layer {layer} has no neuron {neuron}.")
        masks[layer] = sorted(neurons)
    return masks
