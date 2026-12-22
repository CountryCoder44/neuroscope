"""Conversion and validation of user-supplied arrays."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from neuroscope.contracts import FloatArray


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
