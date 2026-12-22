"""Fully connected layers and their weight initialization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import FloatArray
from neuroscope.core.activations import get_activation

INITIALIZERS = ("auto", "he", "xavier", "zeros")


@dataclass(slots=True)
class Dense:
    """Configuration of a fully connected layer: ``a = f(X @ W + b)``.

    Args:
        units: Number of neurons.
        activation: Name of the activation function.
        initializer: ``"auto"`` picks He for ReLU-like activations and Xavier
            otherwise.
        bias_init: Starting value of every bias. A large negative value is a
            reproducible way to create dead ReLU neurons.
    """

    units: int
    activation: str = "linear"
    initializer: str = "auto"
    bias_init: float = 0.0

    def __post_init__(self) -> None:
        """Validate the configuration."""
        if isinstance(self.units, bool) or not isinstance(self.units, int | np.integer):
            raise TypeError("units must be an integer.")
        if self.units < 1:
            raise ValueError("units must be at least 1.")
        get_activation(self.activation)
        if self.initializer not in INITIALIZERS:
            raise ValueError(
                f"Unknown initializer {self.initializer!r}. "
                f"Choose from {sorted(INITIALIZERS)}."
            )

    def initialize(
        self, inputs: int, rng: np.random.Generator
    ) -> tuple[FloatArray, FloatArray]:
        """Draw weights ``(inputs, units)`` and biases ``(units,)``.

        He uses variance ``2 / inputs``; Xavier uses ``2 / (inputs + units)``.
        Both keep signal variance roughly constant across layers.
        """
        kind = self.initializer
        if kind == "auto":
            kind = get_activation(self.activation).initializer
        shape = (inputs, self.units)
        if kind == "zeros":
            weights = np.zeros(shape)
        else:
            fan = inputs if kind == "he" else inputs + self.units
            weights = rng.normal(0.0, np.sqrt(2.0 / fan), shape)
        return weights, np.full(self.units, float(self.bias_init))
