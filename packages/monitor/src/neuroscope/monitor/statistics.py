"""Per-neuron statistics, computed for a whole layer at once."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields

import numpy as np

from neuroscope.contracts import FloatArray, LayerInfo, LayerObservation

#: An output this close to a sigmoid or tanh limit counts as saturated, as a
#: fraction of the function's range.
SATURATION_MARGIN = 0.05
_LIMITS = {"sigmoid": (0.0, 1.0), "tanh": (-1.0, 1.0)}


@dataclass(frozen=True, slots=True)
class LayerStatistics:
    """Statistics for one layer. Every array has one entry per neuron.

    NaN means "not available": not tracked, not applicable (saturation of a
    ReLU, outgoing weights of the output layer), or no earlier snapshot to
    compare with.

    Three different quantities are easy to confuse:

    * ``activation_gradient_*``: how the loss responds to the neuron's output.
    * ``parameter_gradient_*``: how it responds to the neuron's incoming
      weights and bias.
    * ``weight_change`` and ``bias_change``: how far the optimizer actually
      moved those parameters since the previous snapshot.
    """

    info: LayerInfo
    activation_mean: FloatArray
    activation_median: FloatArray
    activation_min: FloatArray
    activation_max: FloatArray
    activation_std: FloatArray
    activation_variance: FloatArray
    zero_fraction: FloatArray
    positive_fraction: FloatArray
    negative_fraction: FloatArray
    saturation_fraction: FloatArray
    activation_gradient_mean_abs: FloatArray
    parameter_gradient_norm: FloatArray
    parameter_gradient_max_abs: FloatArray
    parameter_gradient_variance: FloatArray
    incoming_weight_mean: FloatArray
    incoming_weight_variance: FloatArray
    incoming_weight_norm: FloatArray
    outgoing_weight_norm: FloatArray
    max_abs_weight: FloatArray
    bias: FloatArray
    weight_change: FloatArray
    bias_change: FloatArray

    def neuron(self, index: int) -> dict[str, float]:
        """Return every statistic of one neuron by name."""
        return {name: float(getattr(self, name)[index]) for name in STATISTICS}


STATISTICS: tuple[str, ...] = tuple(
    f.name for f in fields(LayerStatistics) if f.name != "info"
)


@dataclass(frozen=True, slots=True)
class NetworkSnapshot:
    """Statistics of every layer at the end of one epoch."""

    epoch: int
    layers: tuple[LayerStatistics, ...]
    metrics: Mapping[str, float]


def compute_statistics(
    layer: LayerObservation,
    previous: LayerObservation | None = None,
    *,
    activations: bool = True,
    weights: bool = True,
) -> LayerStatistics:
    """Summarize one layer.

    ``previous`` is the same layer at the last snapshot. Gradient statistics
    are computed whenever the observation contains gradients.
    """
    values = dict.fromkeys(STATISTICS, np.full(layer.info.units, np.nan))
    # Non-finite inputs give non-finite statistics; a detector reports them.
    with np.errstate(all="ignore"):
        if activations:
            values |= _activation_statistics(layer)
        if layer.weight_gradients is not None:
            values |= _gradient_statistics(layer)
        if weights:
            values |= _weight_statistics(layer, previous)
    return LayerStatistics(info=layer.info, **values)


def _activation_statistics(layer: LayerObservation) -> dict[str, FloatArray]:
    a = layer.activations
    result = {
        "activation_mean": a.mean(axis=0),
        "activation_median": np.median(a, axis=0),
        "activation_min": a.min(axis=0),
        "activation_max": a.max(axis=0),
        "activation_std": a.std(axis=0),
        "activation_variance": a.var(axis=0),
        "zero_fraction": np.mean(a == 0, axis=0),
        "positive_fraction": np.mean(a > 0, axis=0),
        "negative_fraction": np.mean(a < 0, axis=0),
    }
    if layer.info.activation in _LIMITS:
        low, high = _LIMITS[layer.info.activation]
        margin = SATURATION_MARGIN * (high - low)
        saturated = (a <= low + margin) | (a >= high - margin)
        result["saturation_fraction"] = saturated.mean(axis=0)
    return result


def _gradient_statistics(layer: LayerObservation) -> dict[str, FloatArray]:
    assert layer.weight_gradients is not None and layer.bias_gradients is not None
    g = np.vstack([layer.weight_gradients, layer.bias_gradients])
    result: dict[str, FloatArray] = {
        "parameter_gradient_norm": np.linalg.norm(g, axis=0),
        "parameter_gradient_max_abs": np.abs(g).max(axis=0),
        "parameter_gradient_variance": g.var(axis=0),
    }
    if layer.activation_gradients is not None:
        result["activation_gradient_mean_abs"] = np.abs(
            layer.activation_gradients
        ).mean(axis=0)
    return result


def _weight_statistics(
    layer: LayerObservation, previous: LayerObservation | None
) -> dict[str, FloatArray]:
    w = layer.weights
    result: dict[str, FloatArray] = {
        "incoming_weight_mean": w.mean(axis=0),
        "incoming_weight_variance": w.var(axis=0),
        "incoming_weight_norm": np.linalg.norm(w, axis=0),
        "max_abs_weight": np.abs(w).max(axis=0),
        "bias": layer.biases,
    }
    if layer.outgoing_weights is not None:
        result["outgoing_weight_norm"] = np.linalg.norm(layer.outgoing_weights, axis=1)
    if previous is not None:
        result["weight_change"] = np.linalg.norm(w - previous.weights, axis=0)
        result["bias_change"] = layer.biases - previous.biases
    return result
