"""What every neuron in a layer outputs for every sample."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from neuroscope.contracts import FloatArray, LayerInfo
from neuroscope.studio import theme
from neuroscope.studio.charts.training import layer_label


def value_range(values: FloatArray) -> tuple[float, float]:
    """Return the lowest and highest finite value, or zeros if there are none."""
    finite = values[np.isfinite(values)]
    return (float(np.min(finite)), float(np.max(finite))) if finite.size else (0.0, 0.0)


def activation_heatmap(
    activations: FloatArray,
    labels: FloatArray,
    info: LayerInfo,
    scale: tuple[float, float] | None = None,
) -> go.Figure:
    """Draw neurons as rows and samples, already sorted by class, as columns.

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
                "Neuron %{y}, class %{customdata:.0f}<br>"
                "Activation %{z:.3g}<extra></extra>"
            ),
        )
    )
    for value in np.unique(labels):
        columns = np.flatnonzero(labels == value)
        figure.add_annotation(
            x=float(columns.mean()),
            y=1,
            yref="paper",
            yanchor="bottom",
            showarrow=False,
            text=f"Class {value:.0f}",
        )
        if columns[0] > 0:
            figure.add_vline(x=columns[0] - 0.5, line_color=theme.TEXT, line_width=1)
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
