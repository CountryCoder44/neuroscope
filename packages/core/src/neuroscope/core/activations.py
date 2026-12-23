"""Activation functions and their derivatives.

Each hidden activation maps pre-activations ``z`` to outputs ``a = f(z)`` elementwise.
``derivative`` receives both, because some derivatives are cheapest in terms of
``a`` (sigmoid: ``a(1 - a)``) and others in terms of ``z`` (ReLU: ``z > 0``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import FloatArray

LEAKY_SLOPE = 0.01


@dataclass(frozen=True, slots=True)
class Activation:
    """A named elementwise function with its derivative.

    ``initializer`` names the weight initialization suited to the function.
    """

    name: str
    function: Callable[[FloatArray], FloatArray]
    derivative: Callable[[FloatArray, FloatArray], FloatArray]
    initializer: str


def sigmoid(z: FloatArray) -> FloatArray:
    """Compute ``1 / (1 + exp(-z))`` without overflow.

    For negative ``z`` the equivalent ``exp(z) / (1 + exp(z))`` is used, so the
    exponent is never positive.
    """
    decay = np.exp(-np.abs(z))
    result: FloatArray = np.where(z >= 0, 1.0, decay) / (1.0 + decay)
    return result


def _relu(z: FloatArray) -> FloatArray:
    # The derivative at exactly zero is undefined; zero is the usual choice.
    result: FloatArray = np.maximum(z, 0.0)
    return result


def _leaky_relu(z: FloatArray) -> FloatArray:
    return np.where(z > 0, z, LEAKY_SLOPE * z)


ACTIVATIONS: dict[str, Activation] = {
    a.name: a
    for a in (
        Activation("relu", _relu, lambda z, a: (z > 0).astype(np.float64), "he"),
        Activation(
            "leaky_relu",
            _leaky_relu,
            lambda z, a: np.where(z > 0, 1.0, LEAKY_SLOPE),
            "he",
        ),
        Activation("sigmoid", sigmoid, lambda z, a: a * (1.0 - a), "xavier"),
        Activation("tanh", np.tanh, lambda z, a: 1.0 - a * a, "xavier"),
        Activation("linear", np.copy, lambda z, a: np.ones_like(z), "xavier"),
    )
}


def softmax(z: FloatArray) -> FloatArray:
    """Normalize each row after shifting its largest logit to zero."""
    values = np.exp(z - z.max(axis=1, keepdims=True))
    result: FloatArray = values / values.sum(axis=1, keepdims=True)
    return result


class Softmax:
    """Output-only activation with a full Jacobian."""

    name = "softmax"
    initializer = "xavier"
    function = staticmethod(softmax)


_SOFTMAX = Softmax()


def get_activation(name: str) -> Activation | Softmax:
    """Look up an activation by name, raising ``ValueError`` if unknown."""
    if name == "softmax":
        return _SOFTMAX
    try:
        return ACTIVATIONS[name]
    except KeyError:
        raise ValueError(
            f"Unknown activation {name!r}. Choose from {sorted(ACTIVATIONS)}."
        ) from None
