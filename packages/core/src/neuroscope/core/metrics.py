"""Evaluation metrics."""

from __future__ import annotations

import numpy as np

from neuroscope.contracts import FloatArray


def binary_accuracy(y: FloatArray, outputs: FloatArray) -> float:
    """Fraction of outputs on the correct side of 0.5.

    Non-finite outputs count as wrong.
    """
    correct = ((outputs >= 0.5) == (y >= 0.5)) & np.isfinite(outputs)
    return float(np.mean(correct))
