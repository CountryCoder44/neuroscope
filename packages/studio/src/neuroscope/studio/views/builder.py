"""Configure a network and its training."""

import streamlit as st

from neuroscope.core import ACTIVATIONS, OPTIMIZERS
from neuroscope.studio import limits, state
from neuroscope.studio.config import LayerConfig, RunConfig
from neuroscope.studio.tasks import inputs_for, output_for


def render() -> None:
    """Draw the page."""
    current = state.session().config
    st.caption("Changes take effect when you create the network.")
    left, right = st.columns([3, 2], gap="large")
    with left:
        hidden = _layers(current)
    with right:
        st.subheader("Training")
        optimizer = st.selectbox(
            "Optimizer", OPTIMIZERS, OPTIMIZERS.index(current.optimizer)
        )
        losses = output_for(current.data.name).losses
        loss = st.selectbox("Loss", losses, losses.index(current.loss))
        rate = st.number_input(
            "Learning rate",
            *limits.LEARNING_RATE.range,
            float(current.learning_rate),
            format="%.5f",
        )
        a, b, c = st.columns(3)
        batch = a.number_input(
            "Batch size", *limits.BATCH_SIZE.range, current.batch_size
        )
        epochs = b.number_input("Epochs", *limits.EPOCHS.range, current.epochs)
        seed = c.number_input("Seed", *limits.SEED.range, current.seed)
    try:
        config = RunConfig(
            data=current.data,
            hidden=hidden,
            optimizer=optimizer,
            loss=loss,
            learning_rate=rate,
            batch_size=batch,
            epochs=epochs,
            seed=seed,
        )
    except ValueError as error:
        st.error(str(error))
        return
    st.code(config.build().summary(), language=None)
    create, save = st.columns([1, 1])
    if create.button("Create network", type="primary"):
        state.new_session(config)
        st.success("Network created. Open Training to start it.")
    save.download_button("Save configuration", config.to_json(), "neuroscope.json")
    _load()


def _layers(current: RunConfig) -> tuple[LayerConfig, ...]:
    st.subheader("Layers")
    inputs = inputs_for(current.data.name)
    st.caption(
        f"Input: {inputs} feature{'s' if inputs > 1 else ''}, set by the dataset"
    )
    count = st.number_input(
        "Hidden layers", *limits.HIDDEN_LAYERS.range, len(current.hidden)
    )
    names = list(ACTIVATIONS)
    layers = []
    for i in range(count):
        old = current.hidden[i] if i < len(current.hidden) else LayerConfig()
        units, activation, bias = st.columns(3)
        layers.append(
            LayerConfig(
                units.number_input(
                    f"Hidden {i + 1} neurons",
                    *limits.UNITS.range,
                    old.units,
                    key=f"units_{i}",
                ),
                activation.selectbox(
                    "Activation",
                    names,
                    names.index(old.activation),
                    key=f"activation_{i}",
                ),
                bias.number_input(
                    "Starting bias",
                    *limits.BIAS.range,
                    float(old.bias_init),
                    key=f"bias_{i}",
                    help="Usually 0. A strongly negative value creates dead ReLUs.",
                ),
            )
        )
    st.caption(f"Output: {output_for(current.data.name).description}")
    return tuple(layers)


def _load() -> None:
    file = st.file_uploader("Load a saved configuration", type="json")
    if file and st.button("Load configuration"):
        try:
            state.new_session(RunConfig.from_json(file.getvalue().decode("utf-8")))
        except ValueError as error:
            st.error(f"Could not load this file. {error}")
        else:
            st.rerun()
