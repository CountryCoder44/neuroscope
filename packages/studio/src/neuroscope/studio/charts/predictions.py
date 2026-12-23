"""What the network predicts, drawn in the way that suits the problem."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from neuroscope.contracts import FloatArray
from neuroscope.core import Network
from neuroscope.core.datasets import Dataset
from neuroscope.studio import theme
from neuroscope.studio.charts.heatmap import value_range
from neuroscope.studio.tasks import axis_label, class_label, target_label

HEIGHT = 420
#: Beyond this, shaded regions are too hard to tell apart.
MAP_CLASSES = 3


def predictions(network: Network, data: Dataset, steps: int = 70) -> go.Figure:
    """Draw predictions over the feature space, or count them if it is too large.

    Two features give a map, and one gives a curve when predicting a number.
    Otherwise true and predicted values are compared. Scales depend only on the
    data, so charts of different epochs can be compared.
    """
    features = data.X_train.shape[1]
    if features == 2 and len(data.class_names) <= MAP_CLASSES:
        return _map(network, data, steps)
    if data.class_names:
        return _confusion(network, data)
    return _curve(network, data) if features == 1 else _agreement(network, data)


def class_points(
    figure: go.Figure, points: FloatArray, labels: FloatArray, names: tuple[str, ...]
) -> None:
    """Add samples as markers whose color and shape both show the class."""
    for value, name in enumerate(names):
        color, symbol = theme.CLASS_STYLES[value]
        chosen = points[labels == value]
        figure.add_scatter(
            x=chosen[:, 0],
            y=chosen[:, 1],
            mode="markers",
            name=class_label(name),
            marker={
                "color": color,
                "symbol": symbol,
                "size": 8,
                "line": {"color": theme.SURFACE, "width": 1},
            },
            hoverinfo="skip",
        )


def _map(network: Network, data: Dataset, steps: int) -> go.Figure:
    points = np.vstack([data.X_train, data.X_val])
    targets = np.vstack([data.y_train, data.y_val])[:, 0]
    xs, ys = (_span(points[:, i], 0.4, steps) for i in (0, 1))
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    output = network.predict(grid)
    figure = go.Figure()
    if data.task == "regression":
        bottom, top = value_range(targets)
        figure.add_heatmap(
            x=xs,
            y=ys,
            z=output.reshape(steps, steps),
            zmin=bottom,
            zmax=top,
            colorscale=theme.SEQUENTIAL,
            colorbar={"title": "Value", "thickness": 10},
            hovertemplate="Predicted %{z:.3g}<extra></extra>",
        )
        figure.add_scatter(
            x=points[:, 0],
            y=points[:, 1],
            mode="markers",
            marker={
                "color": targets,
                "colorscale": theme.SEQUENTIAL,
                "cmin": bottom,
                "cmax": top,
                "size": 8,
                "line": {"color": theme.SURFACE, "width": 1},
            },
            customdata=targets,
            hovertemplate="True value %{customdata:.3g}<extra></extra>",
            showlegend=False,
        )
        title = "Predicted value (background) and true values (points)"
        return theme.style(figure, title, height=HEIGHT)
    if data.task == "binary":
        positive = class_label(data.class_names[1])
        figure.add_heatmap(
            x=xs,
            y=ys,
            z=output.reshape(steps, steps),
            zmin=0,
            zmax=1,
            colorscale=theme.DIVERGING,
            opacity=0.55,
            colorbar={"title": f"P({positive})", "thickness": 10},
            hovertemplate=f"P({positive}) %{{z:.2f}}<extra></extra>",
        )
    else:
        _add_regions(figure, xs, ys, output, data.class_names)
    class_points(figure, points, targets, data.class_names)
    return theme.style(figure, "Decision boundary", height=HEIGHT)


def _span(values: FloatArray, margin: float, steps: int) -> FloatArray:
    low, high = value_range(values)
    return np.linspace(low - margin, high + margin, steps)


def _add_regions(
    figure: go.Figure,
    xs: FloatArray,
    ys: FloatArray,
    output: FloatArray,
    names: tuple[str, ...],
) -> None:
    """Shade each region by its most probable class, with its probability on hover."""
    count = len(names)
    winner = output.argmax(axis=1).astype(float)
    winner[~np.isfinite(output).all(axis=1)] = np.nan
    colors = [
        [edge, theme.CLASS_STYLES[k][0]]
        for k in range(count)
        for edge in (k / count, (k + 1) / count)
    ]
    shape = (len(ys), len(xs))
    labels = np.array([class_label(n) for n in names])[output.argmax(axis=1)]
    figure.add_heatmap(
        x=xs,
        y=ys,
        z=winner.reshape(shape),
        zmin=-0.5,
        zmax=count - 0.5,
        colorscale=colors,
        opacity=0.4,
        showscale=False,
        text=labels.reshape(shape),
        customdata=output.max(axis=1).reshape(shape),
        hovertemplate="%{text}, probability %{customdata:.2f}<extra></extra>",
    )


def _curve(network: Network, data: Dataset) -> go.Figure:
    points = np.vstack([data.X_train, data.X_val])
    xs = _span(points, 0.2, 300)
    figure = go.Figure()
    for name, X, y, symbol in (
        ("Training data", data.X_train, data.y_train, "circle"),
        ("Validation data", data.X_val, data.y_val, "circle-open"),
    ):
        figure.add_scatter(
            x=X[:, 0],
            y=y[:, 0],
            mode="markers",
            name=name,
            marker={"color": theme.MUTED, "symbol": symbol, "size": 6},
            opacity=0.6,
            hoverinfo="skip",
        )
    figure.add_scatter(
        x=xs,
        y=network.predict(xs[:, None])[:, 0],
        mode="lines",
        name="Prediction",
        line={"color": theme.BLUE, "width": 3},
        hovertemplate="Predicted %{y:.3g}<extra></extra>",
    )
    bottom, top = value_range(np.vstack([data.y_train, data.y_val]))
    margin = 0.15 * (top - bottom)
    figure.update_xaxes(title=axis_label(data, 0))
    figure.update_yaxes(title=target_label(data))
    figure.update_yaxes(range=[bottom - margin, top + margin])
    return theme.style(figure, "Prediction and data", height=HEIGHT)


def _agreement(network: Network, data: Dataset) -> go.Figure:
    """Compare predicted with true values; perfect predictions lie on the line."""
    truth = data.y_val[:, 0]
    low, high = value_range(np.vstack([data.y_train, data.y_val]))
    figure = go.Figure()
    figure.add_scatter(
        x=[low, high],
        y=[low, high],
        mode="lines",
        name="Perfect",
        line={"color": theme.MUTED, "width": 1},
        hoverinfo="skip",
    )
    figure.add_scatter(
        x=truth,
        y=network.predict(data.X_val)[:, 0],
        mode="markers",
        name="Validation data",
        marker={"color": theme.BLUE, "size": 7},
        hovertemplate="True %{x:.3g}, predicted %{y:.3g}<extra></extra>",
    )
    margin = 0.15 * (high - low)
    figure.update_xaxes(title=f"True {target_label(data)}")
    figure.update_yaxes(title="Predicted", range=[low - margin, high + margin])
    return theme.style(figure, "Predicted against true values", height=HEIGHT)


def _confusion(network: Network, data: Dataset) -> go.Figure:
    names = [class_label(n) for n in data.class_names]
    count = len(names)
    truth = data.y_val[:, 0].astype(int)
    output = network.predict(data.X_val)
    valid = np.isfinite(output).all(axis=1)
    guess = output[:, 0] >= 0.5 if count == 2 else output.argmax(axis=1)
    guess = guess.astype(int)
    counts = np.zeros((count, count), dtype=int)
    np.add.at(counts, (truth[valid], guess[valid]), 1)
    largest = int(np.max(np.bincount(truth)))
    figure = go.Figure(
        go.Heatmap(
            z=counts,
            zmin=0,
            zmax=largest,
            colorscale=theme.SEQUENTIAL,
            showscale=False,
            xgap=2,
            ygap=2,
            text=[[f"True {t}, predicted {p}" for p in names] for t in names],
            hovertemplate="%{text}: %{z}<extra></extra>",
        )
    )
    for i in range(count):
        for j in range(count):
            dark = counts[i, j] > largest / 2
            figure.add_annotation(
                x=j,
                y=i,
                text=str(counts[i, j]),
                showarrow=False,
                font={"size": 16, "color": theme.BACKGROUND if dark else theme.TEXT},
            )
    ticks = {"tickvals": list(range(count)), "ticktext": names, "automargin": True}
    figure.update_xaxes(title="Predicted", **ticks)
    figure.update_yaxes(title="True", autorange="reversed", **ticks)
    title = "Validation samples by true and predicted class"
    return theme.style(figure, title, height=HEIGHT)
