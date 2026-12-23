"""Rebuilds the network at recorded epochs. Contains no Streamlit code."""

from __future__ import annotations

import numpy as np

from neuroscope.contracts import FloatArray
from neuroscope.core import Network
from neuroscope.studio.charts.heatmap import value_range
from neuroscope.studio.charts.layout import FixedView, visible_neurons
from neuroscope.studio.charts.network import node_values
from neuroscope.studio.recording import Frame
from neuroscope.studio.session import TrainingSession

MAX_SAMPLES = 120


class Replay:
    """A recorded run, ready to be shown at any of its recorded epochs.

    Nothing is trained again: each network is rebuilt from saved parameters.
    Scales cover the whole run, so a color means the same at every epoch.
    """

    def __init__(self, run: TrainingSession) -> None:
        """Take the frames recorded so far and find the scales they need."""
        self.run = run
        self.frames: list[Frame] = run.recording.frames()
        self.samples, self.labels = heatmap_samples(run)
        layers = run.network.layer_info()
        largest = {"edge": 0.0, "Activation": 0.0, "Weight": 0.0}
        self.lows = [0.0] * len(layers)
        self.highs = [0.0] * len(layers)
        for i in range(len(self.frames)):
            observation = self.network(i).inspect(self.run.data.X_val)
            for k, layer in enumerate(observation.layers):
                low, high = value_range(layer.activations)
                self.lows[k] = min(self.lows[k], low)
                self.highs[k] = max(self.highs[k], high)
                largest["edge"] = max(
                    largest["edge"], *map(abs, value_range(layer.weights))
                )
                for mode in ("Activation", "Weight"):
                    value = value_range(node_values(layer, mode))[1]
                    largest[mode] = max(largest[mode], value)
        last = run.network.inspect(self.run.data.X_val).layers
        health = self.frames[-1].health if self.frames else {}
        self.view = FixedView(
            tuple(tuple(visible_neurons(layer, health)) for layer in last), largest
        )

    def is_current(self, run: TrainingSession) -> bool:
        """Whether this still covers everything the run has recorded."""
        return (
            self.run is run
            and bool(self.frames)
            and self.frames[-1].epoch == run.recording.epoch
        )

    def network(self, index: int) -> Network:
        """Rebuild the network as it was at this frame."""
        network = self.run.config.build()
        for current, saved in zip(
            network.parameters, self.frames[index].parameters, strict=True
        ):
            current[...] = saved
        return network


def heatmap_samples(run: TrainingSession) -> tuple[FloatArray, FloatArray]:
    """Choose validation samples for a heatmap, sorted by target.

    Returns their features and their targets. Large sets are thinned evenly.
    """
    y = run.data.y_val[:, 0]
    order = np.argsort(y, kind="stable")
    count = min(len(order), MAX_SAMPLES)
    rows = order[np.linspace(0, len(order) - 1, count).astype(int)]
    return run.data.X_val[rows], y[rows]
