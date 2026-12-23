"""Choose and preview the training data."""

import plotly.graph_objects as go
import streamlit as st

from neuroscope.contracts import FloatArray
from neuroscope.core.datasets import Dataset
from neuroscope.studio import limits, state, theme
from neuroscope.studio.components import show
from neuroscope.studio.config import DataConfig
from neuroscope.studio.tasks import (
    ALL_DATASETS,
    axis_label,
    class_label,
    dataset_label,
    output_for,
)

KINDS = {
    "binary": "Two classes",
    "multiclass": "Three classes",
    "regression": "Predicts a number",
}


def render() -> None:
    """Draw the page."""
    run = state.session()
    current = run.config.data
    left, right = st.columns([1, 2], gap="large")
    with left:
        name = st.selectbox(
            "Dataset",
            ALL_DATASETS,
            ALL_DATASETS.index(current.name),
            format_func=dataset_label,
        )
        st.caption(KINDS[output_for(name).task])
        fixed = name == "xor"
        bundled = fixed or name == "iris"
        config = DataConfig(
            name=name,
            samples=st.slider(
                "Samples", *limits.SAMPLES.range, current.samples, 50, disabled=bundled
            ),
            noise=st.slider(
                "Noise",
                *limits.NOISE.range,
                float(current.noise),
                0.01,
                disabled=bundled,
            ),
            validation_split=st.slider(
                "Validation share",
                *limits.VALIDATION_SPLIT.range,
                float(current.validation_split),
                0.05,
                disabled=fixed,
            ),
            seed=st.number_input(
                "Seed", *limits.SEED.range, current.seed, disabled=fixed
            ),
            normalize=st.toggle(
                "Normalize features",
                current.normalize,
                disabled=fixed,
                help="The scaling is calculated from training data only.",
            ),
        )
        if fixed:
            st.caption(
                "XOR has only four points, used for both training and validation. "
                "It shows whether a network can fit, not whether it generalizes."
            )
        elif bundled:
            st.caption("Iris is a fixed set of 150 real flowers.")
        if st.button("Use this dataset", type="primary", disabled=config == current):
            state.new_session(run.config.with_data(config))
            st.rerun()
        st.caption("Changing the dataset starts a new, untrained network.")
    with right:
        _preview(config.load())


def _preview(data: Dataset) -> None:
    axes = (0, 1)
    if len(data.feature_names) > 2:
        names = data.feature_names
        positions = range(len(names))
        a, b = st.columns(2)
        axes = (
            a.selectbox("Horizontal", positions, 2, format_func=lambda i: names[i]),
            b.selectbox("Vertical", positions, 3, format_func=lambda i: names[i]),
        )
    show(_scatter(data, axes), "dataset")


def _scatter(data: Dataset, axes: tuple[int, int]) -> go.Figure:
    figure = go.Figure()
    for split, X, y, filled in (
        ("training", data.X_train, data.y_train[:, 0], True),
        ("validation", data.X_val, data.y_val[:, 0], False),
    ):
        if data.class_names:
            for value, name in enumerate(data.class_names):
                color, shape = theme.CLASS_STYLES[value]
                points = X[y == value][:, axes]
                marker = {
                    "color": color,
                    "size": 8,
                    "symbol": shape if filled else f"{shape}-open",
                }
                label = f"{class_label(name)}, {split}"
                figure.add_scatter(
                    x=points[:, 0],
                    y=points[:, 1],
                    mode="markers",
                    name=label,
                    marker=marker,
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
            _add_values(figure, X, y, split, filled)
    if X.shape[1] == 1:
        figure.update_xaxes(title=axis_label(data, 0))
        figure.update_yaxes(title="Target")
    else:
        figure.update_xaxes(title=axis_label(data, axes[0]))
        figure.update_yaxes(title=axis_label(data, axes[1]))
    title = f"{len(data.X_train)} training and {len(data.X_val)} validation samples"
    theme.style(figure, title, height=520)
    # The legend needs two rows when there are three classes.
    return figure.update_layout(margin={"t": 90})


def _add_values(
    figure: go.Figure, X: FloatArray, y: FloatArray, split: str, filled: bool
) -> None:
    """Color points by their target, on one scale for both splits."""
    figure.add_scatter(
        x=X[:, 0],
        y=X[:, 1],
        mode="markers",
        name=split.capitalize(),
        marker={
            "color": y,
            "coloraxis": "coloraxis",
            "size": 9,
            "symbol": "circle" if filled else "diamond",
        },
        hovertemplate="Target %{marker.color:.3g}<extra></extra>",
    )
    figure.update_layout(
        coloraxis={
            "colorscale": theme.SEQUENTIAL,
            "colorbar": {"title": "Target", "thickness": 10},
        }
    )
