"""Charts about one neuron, and about anomalies over time."""

from __future__ import annotations

from collections.abc import Sequence

import plotly.graph_objects as go

from neuroscope.contracts import Anomaly, FloatArray, NeuronRef
from neuroscope.monitor import NetworkSnapshot
from neuroscope.studio import theme


def history(
    snapshots: Sequence[NetworkSnapshot], ref: NeuronRef, statistic: str, title: str
) -> go.Figure:
    """Plot one statistic of one neuron across epochs."""
    figure = go.Figure(
        go.Scatter(
            x=[s.epoch for s in snapshots],
            y=[
                float(getattr(s.layers[ref.layer], statistic)[ref.neuron])
                for s in snapshots
            ],
            mode="lines",
            line={"color": theme.BLUE, "width": 2},
            hovertemplate="Epoch %{x}: %{y:.4g}<extra></extra>",
        )
    )
    figure.update_xaxes(title="Epoch")
    figure.update_yaxes(rangemode="tozero")
    return theme.style(figure, title, height=230)


def weights(values: FloatArray, labels: Sequence[str], title: str) -> go.Figure:
    """Plot weights as bars colored by sign."""
    figure = go.Figure(
        go.Bar(
            x=list(labels),
            y=values,
            marker={
                "color": [theme.POSITIVE if v >= 0 else theme.NEGATIVE for v in values],
                "cornerradius": 4,
            },
            hovertemplate="%{x}: %{y:.4f}<extra></extra>",
        )
    )
    figure.update_layout(bargap=0.4)
    theme.style(figure, title, height=230)
    return figure.update_xaxes(type="category", tickangle=0, automargin=True)


def anomaly_timeline(anomalies: Sequence[Anomaly], epochs: Sequence[int]) -> go.Figure:
    """Plot how many flagged anomalies were present at each epoch."""
    counts = [
        sum(a.first_epoch <= e < (a.recovered_epoch or float("inf")) for a in anomalies)
        for e in epochs
    ]
    figure = go.Figure(
        go.Scatter(
            x=list(epochs),
            y=counts,
            mode="lines",
            line={"color": theme.BLUE, "width": 2, "shape": "hv"},
            hovertemplate="Epoch %{x}: %{y}<extra></extra>",
        )
    )
    figure.update_xaxes(title="Epoch")
    figure.update_yaxes(rangemode="tozero", dtick=-(-max(counts, default=1) // 5) or 1)
    return theme.style(figure, "Conditions present, by epoch", height=260)
