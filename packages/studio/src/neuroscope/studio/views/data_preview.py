"""A preview of the training data, shared by the dataset pages."""

import plotly.graph_objects as go
import streamlit as st

from neuroscope.contracts import FloatArray
from neuroscope.core.datasets import Dataset
from neuroscope.studio import theme
from neuroscope.studio.components import show
from neuroscope.studio.tasks import axis_label, class_label, target_label


def preview(data: Dataset) -> None:
    """Draw the samples, letting the user choose axes if there are many features."""
    axes = (0, 1)
    if len(data.feature_names) > 2:
        names = data.feature_names
        positions = range(len(names))
        a, b = st.columns(2)
        axes = (
            a.selectbox(
                "Horizontal", positions, len(names) - 2, format_func=lambda i: names[i]
            ),
            b.selectbox(
                "Vertical", positions, len(names) - 1, format_func=lambda i: names[i]
            ),
        )
    show(_scatter(data, axes), "dataset")
    if len(data.class_names) > 3:
        st.caption("Filled symbols are training samples, hollow ones validation.")


def _scatter(data: Dataset, axes: tuple[int, int]) -> go.Figure:
    figure = go.Figure()
    for split, X, y, filled in (
        ("training", data.X_train, data.y_train[:, 0], True),
        ("validation", data.X_val, data.y_val[:, 0], False),
    ):
        if data.class_names:
            for value, name in enumerate(data.class_names):
                color, shape = theme.CLASS_STYLES[value]
                chosen = y == value
                points = X[chosen][:, axes] if X.shape[1] > 1 else X[chosen]
                marker = {
                    "color": color,
                    "size": 8,
                    "symbol": shape if filled else f"{shape}-open",
                }
                label = class_label(name)
                if len(data.class_names) <= 3:
                    label += f", {split}"
                figure.add_scatter(
                    x=points[:, 0],
                    y=points[:, 1] if X.shape[1] > 1 else y[chosen],
                    mode="markers",
                    name=label,
                    marker=marker,
                    showlegend=filled or len(data.class_names) <= 3,
                )
        elif X.shape[1] == 1:
            symbol = "circle" if filled else "circle-open"
            figure.add_scatter(
                x=X[:, 0],
                y=y,
                mode="markers",
                name=split.capitalize(),
                marker={"color": theme.BLUE, "size": 8, "symbol": symbol},
            )
        else:
            _add_values(figure, X[:, axes], y, split, filled)
    if X.shape[1] == 1:
        figure.update_xaxes(title=axis_label(data, 0))
        figure.update_yaxes(title=target_label(data))
        if data.class_names:
            names = [class_label(n) for n in data.class_names]
            figure.update_yaxes(tickvals=list(range(len(names))), ticktext=names)
    else:
        figure.update_xaxes(title=axis_label(data, axes[0]))
        figure.update_yaxes(title=axis_label(data, axes[1]))
    title = f"{len(data.X_train)} training and {len(data.X_val)} validation samples"
    theme.style(figure, title, height=520)
    # The legend can need two rows.
    return figure.update_layout(margin={"t": 90})


def _add_values(
    figure: go.Figure, X: FloatArray, y: FloatArray, split: str, filled: bool
) -> None:
    """Color points by their target, on one scale for both splits."""
    symbol = "circle" if filled else "diamond"
    # Points have many colors, so the legend gets a neutral symbol of its own.
    figure.add_scatter(
        x=[None],
        y=[None],
        mode="markers",
        name=split.capitalize(),
        marker={"color": theme.MUTED, "size": 9, "symbol": symbol},
    )
    figure.add_scatter(
        x=X[:, 0],
        y=X[:, 1],
        mode="markers",
        showlegend=False,
        marker={
            "color": y,
            "coloraxis": "coloraxis",
            "size": 9,
            "symbol": symbol,
        },
        hovertemplate="Target %{marker.color:.3g}<extra></extra>",
    )
    figure.update_layout(
        coloraxis={
            "colorscale": theme.SEQUENTIAL,
            "colorbar": {"title": "Target", "thickness": 10},
        }
    )
