"""Choose and preview the training data."""

from dataclasses import replace

import plotly.graph_objects as go
import streamlit as st

from neuroscope.core.datasets import DATASETS, Dataset
from neuroscope.studio import limits, state, theme
from neuroscope.studio.components import show
from neuroscope.studio.config import DataConfig


def render() -> None:
    """Draw the page."""
    run = state.session()
    current = run.config.data
    left, right = st.columns([1, 2], gap="large")
    with left:
        name = st.selectbox(
            "Dataset",
            DATASETS,
            DATASETS.index(current.name),
            format_func=lambda n: "XOR" if n == "xor" else n.replace("_", " ").title(),
        )
        fixed = name == "xor"
        config = DataConfig(
            name=name,
            samples=st.slider(
                "Samples", *limits.SAMPLES.range, current.samples, 50, disabled=fixed
            ),
            noise=st.slider(
                "Noise", *limits.NOISE.range, float(current.noise), 0.01, disabled=fixed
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
        if st.button("Use this dataset", type="primary", disabled=config == current):
            state.new_session(replace(run.config, data=config))
            st.rerun()
        st.caption("Changing the dataset starts a new, untrained network.")
    with right:
        show(_scatter(config.load()), "dataset")


def _scatter(data: Dataset) -> go.Figure:
    figure = go.Figure()
    for value, color in ((0, theme.RED), (1, theme.BLUE)):
        for split, X, y, filled in (
            ("training", data.X_train, data.y_train, True),
            ("validation", data.X_val, data.y_val, False),
        ):
            points = X[y[:, 0] == value]
            shape = "circle" if value == 0 else "diamond"
            figure.add_scatter(
                x=points[:, 0],
                y=points[:, 1],
                mode="markers",
                name=f"Class {value}, {split}",
                marker={
                    "color": color,
                    "size": 8,
                    "symbol": shape if filled else f"{shape}-open",
                },
            )
    title = f"{len(data.X_train)} training and {len(data.X_val)} validation samples"
    return theme.style(figure, title, height=480)
