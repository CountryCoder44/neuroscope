"""What every neuron in a layer outputs for every sample."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from neuroscope.contracts import FloatArray, LayerInfo
from neuroscope.studio import theme
from neuroscope.studio.charts.training import layer_label
from neuroscope.studio.tasks import class_label


def value_range(values: FloatArray) -> tuple[float, float]:
    """Return the lowest and highest finite value, or zeros if there are none."""
    finite = values[np.isfinite(values)]
    return (float(np.min(finite)), float(np.max(finite))) if finite.size else (0.0, 0.0)


def activation_heatmap(
    activations: FloatArray,
    labels: FloatArray,
    info: LayerInfo,
    class_names: tuple[str, ...],
    scale: tuple[float, float] | None = None,
) -> go.Figure:
    """Draw neurons as rows and samples, already sorted by target, as columns.

    Without ``class_names`` the targets are numbers, increasing from left to right.

    ``scale`` is the lowest and highest activation to cover; by default it is
    taken from this data. Negative values switch to a scale centered on zero.
    """
    low, high = scale or value_range(activations)
    limit = max(abs(low), abs(high)) or 1.0
    signed = low < 0
    samples, units = activations.shape
    figure = go.Figure(
        go.Heatmap(
            z=activations.T,
            zmin=-limit if signed else 0,
            zmax=limit,
            colorscale=theme.DIVERGING if signed else theme.SEQUENTIAL,
            customdata=np.broadcast_to(labels, (units, samples)),
            colorbar={
                "title": {"text": "Activation", "side": "right"},
                "thickness": 10,
            },
            hovertemplate=(
                f"Neuron %{{y}}, {'class' if class_names else 'target'} "
                "%{customdata:.3g}<br>"
                "Activation %{z:.3g}<extra></extra>"
            ),
        )
    )
    for value, name in enumerate(class_names):
        columns = np.flatnonzero(labels == value)
        if not len(columns):
            continue
        figure.add_annotation(
            x=float(columns.mean()),
            y=1,
            yref="paper",
            yanchor="bottom",
            showarrow=False,
            text=class_label(name),
        )
        if columns[0] > 0:
            figure.add_vline(x=columns[0] - 0.5, line_color=theme.TEXT, line_width=1)
    if not class_names:
        for x, anchor, text in ((0, "left", "Low target"), (1, "right", "High target")):
            figure.add_annotation(
                x=x,
                xref="paper",
                xanchor=anchor,
                y=1,
                yref="paper",
                yanchor="bottom",
                showarrow=False,
                text=text,
            )
    theme.style(
        figure,
        f"Activations of {layer_label(info.name)}, by validation sample",
        height=min(560, 150 + 16 * units),
    )
    figure.update_xaxes(showticklabels=False, showgrid=False)
    figure.update_yaxes(
        title="Neuron", autorange="reversed", showgrid=False, tickformat="d"
    )
    if units <= 20:
        figure.update_yaxes(dtick=1)
    return figure
