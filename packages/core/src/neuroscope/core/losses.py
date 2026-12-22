"""Loss functions, averaged over samples and output units.

``output_delta`` returns ``dL/dz`` at the output layer, multiplied by the number
of samples, so row ``i`` belongs to sample ``i``'s own loss.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import FloatArray
from neuroscope.core.activations import Activation

#: Keeps predictions away from 0 and 1, where log and division are undefined.
EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class Loss:
    """A named loss with its value and its per-sample gradient ``dL/da``."""

    name: str
    value: Callable[[FloatArray, FloatArray], float]
    gradient: Callable[[FloatArray, FloatArray], FloatArray]

    def output_delta(
        self, y: FloatArray, z: FloatArray, a: FloatArray, activation: Activation
    ) -> FloatArray:
        """Return per-sample ``dL/dz`` for the output layer.

        For sigmoid with binary cross-entropy the chain rule simplifies to
        ``a - y``. Using that form avoids dividing by ``a(1 - a)``, which
        underflows when the output saturates.
        """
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


LOSSES: dict[str, Loss] = {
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
