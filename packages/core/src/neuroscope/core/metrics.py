"""Evaluation metrics."""

from __future__ import annotations

import numpy as np

from neuroscope.contracts import FloatArray
from neuroscope.core.losses import Loss


def binary_accuracy(y: FloatArray, outputs: FloatArray) -> float:
    """Fraction of outputs on the correct side of 0.5.

    Non-finite outputs count as wrong.
    """
    correct = ((outputs >= 0.5) == (y >= 0.5)) & np.isfinite(outputs)
    return float(np.mean(correct))


def categorical_accuracy(y: FloatArray, outputs: FloatArray) -> float:
    """Compare winning classes with one-hot targets, counting invalid rows wrong."""
    correct = outputs.argmax(axis=1) == y.argmax(axis=1)
    return float(np.mean(correct & np.isfinite(outputs).all(axis=1)))


def evaluation_metrics(
    loss: Loss, y: FloatArray, z: FloatArray, a: FloatArray
) -> dict[str, float]:
    """Compute mean loss and the appropriate classification metric."""
    with np.errstate(over="ignore", invalid="ignore"):
        results = {"loss": loss.from_output(y, z, a)}
    if loss.name == "binary_crossentropy":
        results["accuracy"] = binary_accuracy(y, a)
    elif loss.name == "categorical_crossentropy":
        results["accuracy"] = categorical_accuracy(y, a)
    return results
