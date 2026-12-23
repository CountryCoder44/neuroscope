"""Choose and preview the training data."""

import streamlit as st

from neuroscope.studio import limits, state
from neuroscope.studio.config import DataConfig
from neuroscope.studio.session import TrainingSession
from neuroscope.studio.tasks import ALL_DATASETS, dataset_label
from neuroscope.studio.views import own_data
from neuroscope.studio.views.data_preview import preview

KINDS = {
    "binary": "Two classes",
    "multiclass": "Three classes",
    "regression": "Predicts a number",
}


BUILT_IN, OWN = "Built-in", "Your own CSV file"


def render() -> None:
    """Draw the page."""
    run = state.session()
    current = BUILT_IN if isinstance(run.config.data, DataConfig) else OWN
    source = st.segmented_control("Data", (BUILT_IN, OWN), default=current) or current
    if source == OWN:
        own_data.render(run)
    else:
        _built_in(run)


def _built_in(run: TrainingSession) -> None:
    used = run.config.data
    current = used if isinstance(used, DataConfig) else DataConfig()
    left, right = st.columns([1, 2], gap="large")
    with left:
        name = st.selectbox(
            "Dataset",
            ALL_DATASETS,
            ALL_DATASETS.index(current.name),
            format_func=dataset_label,
        )
        st.caption(KINDS[DataConfig(name).output.task])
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
        if st.button("Use this dataset", type="primary", disabled=config == used):
            state.new_session(run.config.with_data(config))
            st.rerun()
        st.caption("Changing the dataset starts a new, untrained network.")
    with right:
        preview(config.load())
