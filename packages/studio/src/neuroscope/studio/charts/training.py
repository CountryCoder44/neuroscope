"""Charts of how training is going."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go

from neuroscope.contracts import FloatArray
from neuroscope.core import History, Network
from neuroscope.core.datasets import Dataset
from neuroscope.monitor import NetworkSnapshot
from neuroscope.studio import theme

#: Categorical colors in their validated order, one per layer.
LAYER_COLORS = (
    "#338ced",
    "#e76624",
    "#00a888",
    "#d28e05",
    "#e24d8b",
    "#0aac23",
    "#9887ef",
    "#eb6263",
)


def metric(history: History, name: str, epoch: int | None = None) -> go.Figure:
    """Plot a metric with its validation counterpart, marking ``epoch`` if given."""
    figure = go.Figure()
    for key, label, color in (
        (name, "Training", theme.TRAINING),
        (f"val_{name}", "Validation", theme.VALIDATION),
    ):
        values = history[key]
        figure.add_scatter(
            x=list(range(1, len(values) + 1)),
            y=values,
            name=label,
            mode="lines",
            line={"color": color, "width": 2},
        )
    if epoch is not None:
        figure.add_vline(x=epoch, line_color=theme.TEXT, line_width=1)
    figure.update_layout(hovermode="x unified")
    figure.update_xaxes(title="Epoch")
    if name == "accuracy":
        figure.update_yaxes(tickformat=".0%")
    return theme.style(figure, name.capitalize())


def gradient_flow(snapshots: Sequence[NetworkSnapshot]) -> go.Figure:
    """Plot each layer's mean parameter gradient norm on a log scale."""
    figure = go.Figure()
    epochs = [s.epoch for s in snapshots]
    layers = snapshots[-1].layers if snapshots else ()
    for i, layer in enumerate(layers):
        values = [float(s.layers[i].parameter_gradient_norm.mean()) for s in snapshots]
        figure.add_scatter(
            x=epochs,
            y=values,
            name=layer_label(layer.info.name),
            mode="lines",
            line={"color": LAYER_COLORS[i % len(LAYER_COLORS)], "width": 2},
        )
    figure.update_layout(hovermode="x unified")
    figure.update_xaxes(title="Epoch")
    figure.update_yaxes(type="log", exponentformat="power", dtick=1)
    return theme.style(figure, "Mean gradient norm per neuron, by layer")


def distribution(values: FloatArray, title: str) -> go.Figure:
    """Plot a histogram of the finite values."""
    finite = values[np.isfinite(values)]
    figure = go.Figure(
        go.Histogram(x=finite.ravel(), nbinsx=40, marker={"color": theme.BLUE})
    )
    figure.update_layout(bargap=0.06)
    figure.update_yaxes(title="Count")
    return theme.style(figure, title)


def decision_boundary(network: Network, data: Dataset, steps: int = 70) -> go.Figure:
    """Plot predicted probability over the feature plane, with the data."""
    points = np.vstack([data.X_train, data.X_val])
    low, high = points.min(axis=0) - 0.4, points.max(axis=0) + 0.4
    xs, ys = (np.linspace(low[i], high[i], steps) for i in (0, 1))
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    figure = go.Figure(
        go.Heatmap(
            x=xs,
            y=ys,
            z=network.predict(grid).reshape(steps, steps),
            zmin=0,
            zmax=1,
            colorscale=theme.DIVERGING,
            opacity=0.55,
            colorbar={"title": "P(class 1)", "thickness": 10},
            hovertemplate="P(class 1) %{z:.2f}<extra></extra>",
        )
    )
    labels = np.vstack([data.y_train, data.y_val])[:, 0]
    for value, color, symbol in ((0, theme.RED, "circle"), (1, theme.BLUE, "diamond")):
        chosen = points[labels == value]
        figure.add_scatter(
            x=chosen[:, 0],
            y=chosen[:, 1],
            mode="markers",
            name=f"Class {value}",
            marker={
                "color": color,
                "symbol": symbol,
                "size": 8,
                "line": {"color": theme.SURFACE, "width": 1},
            },
            hoverinfo="skip",
        )
    return theme.style(figure, "Decision boundary", height=420)


def layer_label(name: str) -> str:
    """Turn ``hidden_1`` into ``Hidden 1``."""
    return name.replace("_", " ").capitalize()
