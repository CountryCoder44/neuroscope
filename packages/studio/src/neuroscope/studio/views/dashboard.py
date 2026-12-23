"""Overview of the current run, and ready-made starting points."""

import streamlit as st

from neuroscope.studio import model_files, state
from neuroscope.studio.charts.network import network_figure
from neuroscope.studio.components import accuracy, metric_row, number, show
from neuroscope.studio.config import PRESETS
from neuroscope.studio.session import TrainingSession


def render() -> None:
    """Draw the page."""
    run = state.session()
    report = run.monitor.report()
    metric_row(
        {
            "Status": run.status,
            "Epoch": f"{run.trainer.epoch} / {run.config.epochs}",
            **accuracy(run, "Val. accuracy", run.metrics.get("val_accuracy")),
            "Val. loss": number(run.metrics.get("val_loss")),
            "Flagged neurons": len(report.flagged_neurons()),
            "Parameters": f"{run.network.parameter_count:,}",
        }
    )
    st.subheader("Start from an example")
    st.caption("Loading an example replaces the current run.")
    columns = [c for _ in range(0, len(PRESETS), 3) for c in st.columns(3)]
    for column, (name, (description, config)) in zip(
        columns, PRESETS.items(), strict=False
    ):
        with column.container(border=True):
            st.markdown(f"**{name}**")
            st.caption(description)
            if st.button("Load", key=f"load_{name}"):
                state.new_session(config)
                st.toast(f"Loaded {name}. Open Training to start it.")
                st.rerun()
    _model_files(run)
    show(network_figure(run.observe(), report.health), "dashboard_network")


def _model_files(run: TrainingSession) -> None:
    st.subheader("Model files")
    save, load = st.columns(2, gap="large")
    save.caption("Saves the current network with its weights and settings.")
    save.download_button(
        "Save model",
        lambda: model_files.to_bytes(run),
        "model.nscope",
        disabled=not run.metrics,
        help="Train the network first",
    )
    file = load.file_uploader("Open a saved model", type="nscope")
    if file and load.button("Open model"):
        try:
            opened = model_files.from_bytes(file.getvalue(), state.table())
        except ValueError as error:
            load.error(f"Could not open this model. {error}")
            return
        state.new_session(opened.config, network=opened.network)
        st.toast(opened.note)
        st.rerun()
