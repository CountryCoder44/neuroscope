"""Gradient-based optimizers that update parameter arrays in place."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from neuroscope.contracts import FloatArray


class Optimizer(Protocol):
    """Applies one update to a fixed, ordered list of parameters."""

    learning_rate: float

    def step(
        self, parameters: Sequence[FloatArray], gradients: Sequence[FloatArray]
    ) -> None:
        """Update every parameter in place from its gradient."""
        ...


class SGD:
    """Stochastic gradient descent with optional momentum.

    ``v = momentum * v - learning_rate * g`` and ``w = w + v``. With zero
    momentum this is plain gradient descent.
    """

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0) -> None:
        """Create the optimizer; ``momentum`` must be in ``[0, 1)``."""
        _check_rate(learning_rate)
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1).")
        self.learning_rate = learning_rate
        self.momentum = momentum
        self._velocity: list[FloatArray] = []

    def step(
        self, parameters: Sequence[FloatArray], gradients: Sequence[FloatArray]
    ) -> None:
        """Update every parameter in place from its gradient."""
        if not self._velocity:
            self._velocity = [np.zeros_like(p) for p in parameters]
        for p, g, v in zip(parameters, gradients, self._velocity, strict=True):
            v *= self.momentum
            v -= self.learning_rate * g
            p += v


class Adam:
    """Adam (Kingma & Ba, 2015), with bias-corrected moment estimates."""

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        """Create the optimizer; both betas must be in ``[0, 1)``."""
        _check_rate(learning_rate)
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError("beta1 and beta2 must be in [0, 1).")
        self.learning_rate = learning_rate
        self.beta1, self.beta2, self.epsilon = beta1, beta2, epsilon
        self._m: list[FloatArray] = []
        self._v: list[FloatArray] = []
        self._t = 0

    def step(
        self, parameters: Sequence[FloatArray], gradients: Sequence[FloatArray]
    ) -> None:
        """Update every parameter in place from its gradient."""
        if not self._m:
            self._m = [np.zeros_like(p) for p in parameters]
            self._v = [np.zeros_like(p) for p in parameters]
        self._t += 1
        correct1 = 1.0 - self.beta1**self._t
        correct2 = 1.0 - self.beta2**self._t
        for p, g, m, v in zip(parameters, gradients, self._m, self._v, strict=True):
            m += (1.0 - self.beta1) * (g - m)
            v += (1.0 - self.beta2) * (g * g - v)
            p -= (
                self.learning_rate
                * (m / correct1)
                / (np.sqrt(v / correct2) + self.epsilon)
            )


OPTIMIZERS = ("sgd", "momentum", "adam")


def make_optimizer(name: str, learning_rate: float) -> Optimizer:
    """Create a fresh optimizer by name. ``"momentum"`` is SGD with 0.9."""
    if name == "sgd":
        return SGD(learning_rate)
    if name == "momentum":
        return SGD(learning_rate, momentum=0.9)
    if name == "adam":
        return Adam(learning_rate)
    raise ValueError(f"Unknown optimizer {name!r}. Choose from {sorted(OPTIMIZERS)}.")


def _check_rate(learning_rate: float) -> None:
    if not (np.isfinite(learning_rate) and learning_rate > 0):
        raise ValueError("learning_rate must be a positive, finite number.")


def clip_by_global_norm(gradients: Sequence[FloatArray], limit: float) -> float:
    """Scale gradients in place so their joint L2 norm is at most ``limit``.

    Returns the norm before clipping. Direction is preserved.
    """
    norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in gradients)))
    if norm > limit:
        for g in gradients:
            g *= limit / norm
    return norm
