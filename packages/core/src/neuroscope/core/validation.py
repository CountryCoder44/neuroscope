"""Conversion and validation of user-supplied arrays."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from neuroscope.contracts import FloatArray
from neuroscope.core.dense import Dense


def as_features(X: ArrayLike, input_size: int) -> FloatArray:
    """Return ``X`` as a finite float array of shape ``(samples, input_size)``."""
    array = np.asarray(X, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != input_size:
        raise ValueError(
            f"X must have shape (samples, {input_size}); got {array.shape}."
        )
    return _checked(array, "X")


def as_targets(y: ArrayLike, samples: int, units: int) -> FloatArray:
    """Return ``y`` with shape ``(samples, units)``; 1-D is fine for one unit."""
    array = np.asarray(y, dtype=np.float64)
    if array.ndim == 1 and units == 1:
        array = array[:, None]
    if array.shape != (samples, units):
        raise ValueError(f"y must have shape ({samples}, {units}); got {array.shape}.")
    return _checked(array, "y")


def _checked(array: FloatArray, name: str) -> FloatArray:
    if not len(array):
        raise ValueError(f"{name} is empty.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return array


def validate_output(layers: list[Dense], loss: str) -> None:
    """Enforce output-only activations and compatible loss functions."""
    if any(layer.activation == "softmax" for layer in layers[:-1]):
        raise ValueError(
            "Use softmax only on the output layer. Use tanh or ReLU for hidden layers."
        )
    output = layers[-1]
    softmax = output.activation == "softmax"
    categorical = loss == "categorical_crossentropy"
    if softmax != categorical or (softmax and output.units < 2):
        raise ValueError(
            "Pair softmax (at least 2 units) with categorical_crossentropy."
        )
    if loss == "binary_crossentropy" and layers[-1].activation != "sigmoid":
        raise ValueError(
            "binary_crossentropy needs probabilities: give the output layer "
            "a sigmoid activation."
        )


def training_targets(y: ArrayLike, samples: int, units: int, loss: str) -> FloatArray:
    """Normalize class indices to one-hot rows and validate target ranges."""
    if loss == "categorical_crossentropy":
        rows = np.asarray(y, dtype=np.float64)
        if rows.shape in ((samples,), (samples, 1)):
            labels = _checked(rows, "y").reshape(-1)
            if np.any((labels < 0) | (labels >= units) | (labels != np.floor(labels))):
                raise ValueError(
                    f"Class numbers must be whole numbers from 0 to {units - 1}."
                )
            result = np.zeros((samples, units))
            result[np.arange(samples), labels.astype(int)] = 1
            return result
        rows = as_targets(rows, samples, units)
        if not np.all((rows == 0) | (rows == 1)) or not np.all(rows.sum(axis=1) == 1):
            raise ValueError("One-hot rows must contain one 1 and otherwise zeros.")
        return rows
    targets = as_targets(y, samples, units)
    if loss == "binary_crossentropy" and (np.any((targets < 0) | (targets > 1))):
        raise ValueError("binary_crossentropy targets must be between 0 and 1.")
    return targets
