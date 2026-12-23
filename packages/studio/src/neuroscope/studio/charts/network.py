"""The interactive network diagram."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping

import numpy as np
import plotly.graph_objects as go

from neuroscope.contracts import (
    FloatArray,
    LayerObservation,
    NetworkObservation,
    NeuronRef,
)
from neuroscope.monitor import NeuronHealth
from neuroscope.studio import theme
from neuroscope.studio.charts.layout import Column, FixedView, visible_neurons
from neuroscope.studio.charts.training import layer_label

MODES = ("Health", "Activation", "Weight", "Gradient", "Ablation")
_ACTIVE = theme.HealthStyle("Active", theme.BLUE, "circle", "")
_DISABLED = theme.HealthStyle("Disabled", "#7d8590", "circle-x-open", "")
_WIDTHS = (0.4, 1.2, 2.4, 4.0)
_VALUE_NAMES = {
    "Activation": "Mean absolute activation",
    "Weight": "Incoming weight norm",
    "Gradient": "Mean absolute activation gradient",
}


def network_figure(
    observation: NetworkObservation,
    health: Mapping[NeuronRef, NeuronHealth],
    mode: str = "Health",
    selected: NeuronRef | None = None,
    disabled: Collection[NeuronRef] = (),
    view: FixedView | None = None,
) -> go.Figure:
    """Draw neurons as nodes and weights as lines.

    Line color shows a weight's sign and width its magnitude relative to the
    largest weight. ``disabled`` marks neurons in the Ablation view; it does
    not change the observation. ``view`` fixes the neurons and scales. Node traces carry
    ``[layer, neuron]`` as custom data.
    """
    layers = observation.layers
    inputs = Column(0, list(range(layers[0].info.inputs)))
    columns = [
        Column(
            i + 1,
            list(view.neurons[i]) if view else visible_neurons(layer, health, selected),
        )
        for i, layer in enumerate(layers)
    ]
    scales = view.largest if view else {}
    figure = go.Figure()
    _add_edges(figure, layers, [inputs, *columns], scales.get("edge"))
    figure.add_scatter(
        x=[0] * len(inputs.neurons),
        y=[inputs.y(k) for k in range(len(inputs.neurons))],
        mode="markers+text",
        text=[f"x{j + 1}" for j in inputs.neurons],
        textposition="middle left",
        marker={"size": 16, "color": theme.SURFACE, "line": _ring(theme.MUTED)},
        name="Input",
        showlegend=False,
        hoverinfo="skip",
    )
    if mode == "Health":
        styles = {ref: theme.health_style(state) for ref, state in health.items()}
        _add_styled_nodes(figure, layers, columns, styles, theme.health_style(None))
    elif mode == "Ablation":
        _add_styled_nodes(
            figure, layers, columns, dict.fromkeys(disabled, _DISABLED), _ACTIVE
        )
    else:
        _add_value_nodes(figure, layers, columns, mode, scales.get(mode))
    if selected:
        _add_selection(figure, columns, selected)
    for column, layer in zip(columns, layers, strict=True):
        shown, total = len(column.neurons), layer.info.units
        count = f"{shown} of {total}" if shown < total else str(total)
        figure.add_annotation(
            x=column.x,
            y=-0.02,
            yref="paper",
            yanchor="top",
            showarrow=False,
            text=f"{layer_label(layer.info.name)}<br>{layer.info.activation} ({count})",
        )
    theme.style(figure, f"{mode} view", height=540)
    figure.update_layout(margin={"b": 60}, clickmode="event+select")
    figure.update_xaxes(visible=False, range=[-0.4, len(layers) + 0.4])
    figure.update_yaxes(visible=False)
    return figure


def _add_edges(
    figure: go.Figure,
    layers: tuple[LayerObservation, ...],
    columns: list[Column],
    largest: float | None,
) -> None:
    """Add weights grouped by sign and width, to keep the trace count small."""
    if largest is None:
        largest = max(
            float(np.nan_to_num(np.abs(layer.weights)).max()) for layer in layers
        )
    largest = largest or 1.0
    paths: dict[tuple[bool, int], tuple[list[float | None], list[float | None]]]
    paths = defaultdict(lambda: ([], []))
    for layer, left, right in zip(layers, columns, columns[1:], strict=False):
        for a, i in enumerate(left.neurons):
            for b, j in enumerate(right.neurons):
                weight = float(layer.weights[i, j])
                if not np.isfinite(weight) or weight == 0:
                    continue
                step = min(int(abs(weight) / largest * len(_WIDTHS)), len(_WIDTHS) - 1)
                xs, ys = paths[weight > 0, step]
                xs += [left.x, right.x, None]
                ys += [left.y(a), right.y(b), None]
    named: set[bool] = set()
    for (positive, step), (xs, ys) in sorted(paths.items(), reverse=True):
        figure.add_scatter(
            x=xs,
            y=ys,
            mode="lines",
            line={
                "color": theme.POSITIVE if positive else theme.NEGATIVE,
                "width": _WIDTHS[step],
            },
            opacity=0.25 + 0.15 * step,
            name="Positive weight" if positive else "Negative weight",
            legendgroup=str(positive),
            showlegend=positive not in named,
            hoverinfo="skip",
        )
        named.add(positive)


def _add_styled_nodes(
    figure: go.Figure,
    layers: tuple[LayerObservation, ...],
    columns: list[Column],
    styles: Mapping[NeuronRef, theme.HealthStyle],
    default: theme.HealthStyle,
) -> None:
    groups: dict[theme.HealthStyle, list[tuple[float, float, int, int]]]
    groups = defaultdict(list)
    for layer, column in zip(layers, columns, strict=True):
        for k, j in enumerate(column.neurons):
            style = styles.get(NeuronRef(layer.info.index, j), default)
            groups[style].append((column.x, column.y(k), layer.info.index, j))
    for style, nodes in groups.items():
        figure.add_scatter(
            x=[n[0] for n in nodes],
            y=[n[1] for n in nodes],
            customdata=[[n[2], n[3]] for n in nodes],
            mode="markers",
            marker={
                "size": 20,
                "color": style.color,
                "symbol": style.symbol,
                "line": _ring(theme.SURFACE),
            },
            name=style.label,
            hovertemplate=(
                "Layer %{customdata[0]}, neuron %{customdata[1]}<br>"
                f"{style.label}<extra></extra>"
            ),
        )


def _add_value_nodes(
    figure: go.Figure,
    layers: tuple[LayerObservation, ...],
    columns: list[Column],
    mode: str,
    largest: float | None,
) -> None:
    xs, ys, refs, values = [], [], [], []
    for layer, column in zip(layers, columns, strict=True):
        layer_values = node_values(layer, mode)
        for k, j in enumerate(column.neurons):
            xs.append(column.x)
            ys.append(column.y(k))
            refs.append([layer.info.index, j])
            values.append(float(layer_values[j]))
    figure.add_scatter(
        x=xs,
        y=ys,
        customdata=refs,
        mode="markers",
        showlegend=False,
        marker={
            "size": 20,
            "color": values,
            "colorscale": theme.SEQUENTIAL,
            "cmin": 0,
            "cmax": largest or None,
            "line": _ring(theme.SURFACE),
            "colorbar": {
                "title": {"text": _VALUE_NAMES[mode], "side": "right"},
                "thickness": 10,
            },
        },
        hovertemplate=(
            "Layer %{customdata[0]}, neuron %{customdata[1]}<br>"
            f"{_VALUE_NAMES[mode]}: %{{marker.color:.3g}}<extra></extra>"
        ),
    )


def node_values(layer: LayerObservation, mode: str) -> FloatArray:
    """Return the number each neuron's color stands for in a value view."""
    if mode == "Weight":
        result: FloatArray = np.linalg.norm(layer.weights, axis=0)
        return result
    source = layer.activations if mode == "Activation" else layer.activation_gradients
    if source is None:
        return np.full(layer.info.units, np.nan)
    return np.abs(source).mean(axis=0)


def _add_selection(
    figure: go.Figure, columns: list[Column], selected: NeuronRef
) -> None:
    column = columns[selected.layer]
    figure.add_scatter(
        x=[column.x],
        y=[column.y(column.neurons.index(selected.neuron))],
        mode="markers",
        marker={
            "size": 32,
            "symbol": "circle-open",
            "color": theme.TEXT,
            "line": {"width": 2},
        },
        name="Selected",
        hoverinfo="skip",
    )


def _ring(color: str) -> dict[str, object]:
    return {"color": color, "width": 2}
