"""A scripted model, so Monitor can be tested without NeuroScope Core."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from neuroscope.contracts import (
    EpochEnd,
    FloatArray,
    LayerInfo,
    LayerObservation,
    NetworkObservation,
    TrainBegin,
)
from neuroscope.monitor import Monitor


def observation(
    activations: FloatArray,
    activation: str = "relu",
    weights: FloatArray | None = None,
    outgoing: FloatArray | None = None,
) -> LayerObservation:
    units = activations.shape[1]
    w = np.ones((2, units)) if weights is None else weights
    return LayerObservation(
        info=LayerInfo(0, "hidden_1", w.shape[0], units, activation),
        activations=activations,
        weights=w,
        biases=np.zeros(units),
        outgoing_weights=outgoing,
        activation_gradients=np.ones_like(activations),
        weight_gradients=np.ones_like(w),
        bias_gradients=np.ones(units),
    )


def healthy(units: int = 8, samples: int = 200) -> FloatArray:
    rng = np.random.default_rng(0)
    return np.maximum(rng.normal(size=(samples, units)), 0)


@dataclass
class ScriptedModel:
    """Returns whatever ``layer`` is currently set to."""

    layer: LayerObservation
    inputs_seen: list[FloatArray] = field(default_factory=list)

    def layer_info(self) -> tuple[LayerInfo, ...]:
        return (self.layer.info,)

    def inspect(self, X: FloatArray, y: FloatArray | None = None) -> NetworkObservation:
        self.inputs_seen.append(X)
        return NetworkObservation((self.layer,), loss=0.5)


def begin(monitor: Monitor, model: ScriptedModel, samples: int = 200) -> None:
    X = np.arange(samples * 2, dtype=float).reshape(samples, 2)
    monitor.on_train_begin(TrainBegin(model, X, np.zeros((samples, 1)), 100, 32))


def run_epoch(monitor: Monitor, model: ScriptedModel, epoch: int) -> None:
    monitor.on_epoch_end(EpochEnd(model, epoch, {"loss": 0.5}, 0.01, lambda: None))
