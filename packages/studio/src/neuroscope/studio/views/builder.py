"""Configure a network and its training."""

import streamlit as st

from neuroscope.core import ACTIVATIONS, LOSSES, OPTIMIZERS
from neuroscope.studio import state
from neuroscope.studio.config import LayerConfig, RunConfig

MAX_LAYERS = 6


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
        losses = list(LOSSES)
        loss = st.selectbox("Loss", losses, losses.index(current.loss))
        rate = st.number_input(
            "Learning rate", 1e-5, 100.0, current.learning_rate, format="%.5f"
        )
        a, b, c = st.columns(3)
        batch = a.number_input("Batch size", 1, 4096, current.batch_size)
        epochs = b.number_input("Epochs", 1, 5000, current.epochs)
        seed = c.number_input("Seed", 0, 2**31 - 1, current.seed)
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
    st.caption("Input: 2 features, set by the dataset")
    count = st.number_input("Hidden layers", 0, MAX_LAYERS, len(current.hidden))
    names = list(ACTIVATIONS)
    layers = []
    for i in range(count):
        old = current.hidden[i] if i < len(current.hidden) else LayerConfig()
        units, activation, bias = st.columns(3)
        layers.append(
            LayerConfig(
                units.number_input(
                    f"Hidden {i + 1} neurons", 1, 256, old.units, key=f"units_{i}"
                ),
                activation.selectbox(
                    "Activation",
                    names,
                    names.index(old.activation),
                    key=f"activation_{i}",
                ),
                bias.number_input(
                    "Starting bias",
                    -100.0,
                    100.0,
                    old.bias_init,
                    key=f"bias_{i}",
                    help="Usually 0. A strongly negative value creates dead ReLUs.",
                ),
            )
        )
    st.caption("Output: 1 sigmoid neuron, the probability of class 1")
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
