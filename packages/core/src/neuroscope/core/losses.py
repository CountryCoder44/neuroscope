"""Loss functions, averaged over samples.

Binary cross-entropy and squared error also average over output units; categorical
cross-entropy sums over classes.

``output_delta`` returns ``dL/dz`` at the output layer, multiplied by the number
of samples, so row ``i`` belongs to sample ``i``'s own loss.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import FloatArray
from neuroscope.core.activations import Activation, Softmax

#: Keeps predictions away from 0 and 1, where log and division are undefined.
EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class Loss:
    """A named loss with its value and its per-sample gradient ``dL/da``."""

    name: str
    value: Callable[[FloatArray, FloatArray], float]
    gradient: Callable[[FloatArray, FloatArray], FloatArray]

    def from_output(self, y: FloatArray, z: FloatArray, a: FloatArray) -> float:
        """Use logits for categorical loss to retain underflowed probabilities."""
        if self.name != "categorical_crossentropy":
            return self.value(y, a)
        shifted = z - z.max(axis=1, keepdims=True)
        log_sum = np.log(np.exp(shifted).sum(axis=1))
        return float(np.mean(log_sum - (y * shifted).sum(axis=1)))

    def output_delta(
        self,
        y: FloatArray,
        z: FloatArray,
        a: FloatArray,
        activation: Activation | Softmax,
    ) -> FloatArray:
        """Return per-sample ``dL/dz`` for the output layer.

        For sigmoid with binary cross-entropy the chain rule simplifies to
        ``a - y``. Using that form avoids dividing by ``a(1 - a)``, which
        underflows when the output saturates.
        """
        if isinstance(activation, Softmax):
            return a - y
        if self.name == "binary_crossentropy" and activation.name == "sigmoid":
            delta: FloatArray = (a - y) / y.shape[1]
            return delta
        return self.gradient(y, a) * activation.derivative(z, a)


def _bce(y: FloatArray, a: FloatArray) -> float:
    p = np.clip(a, EPSILON, 1.0 - EPSILON)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _bce_gradient(y: FloatArray, a: FloatArray) -> FloatArray:
    p = np.clip(a, EPSILON, 1.0 - EPSILON)
    result: FloatArray = (p - y) / (p * (1.0 - p)) / y.shape[1]
    return result


def _mse(y: FloatArray, a: FloatArray) -> float:
    return float(np.mean((a - y) ** 2))


def _categorical(y: FloatArray, a: FloatArray) -> float:
    if y.shape != a.shape:  # Broadcasting class numbers would give a wrong loss.
        raise ValueError(
            "categorical_crossentropy needs one-hot targets with the same shape as "
            f"the predictions, {a.shape}; got {y.shape}."
        )
    return float(
        -np.mean(np.sum(y * np.log(np.maximum(a, np.finfo(float).tiny)), axis=1))
    )


def _categorical_gradient(y: FloatArray, a: FloatArray) -> FloatArray:
    result: FloatArray = -y / np.maximum(a, np.finfo(float).tiny)
    return result


LOSSES: dict[str, Loss] = {
    "categorical_crossentropy": Loss(
        "categorical_crossentropy", _categorical, _categorical_gradient
    ),
    "binary_crossentropy": Loss("binary_crossentropy", _bce, _bce_gradient),
    "mse": Loss("mse", _mse, lambda y, a: 2.0 * (a - y) / y.shape[1]),
}


def get_loss(name: str) -> Loss:
    """Look up a loss by name, raising ``ValueError`` if unknown."""
    try:
        return LOSSES[name]
    except KeyError:
        raise ValueError(
            f"Unknown loss {name!r}. Choose from {sorted(LOSSES)}."
        ) from None
