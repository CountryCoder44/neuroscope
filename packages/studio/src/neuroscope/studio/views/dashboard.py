"""Overview of the current run, and ready-made starting points."""

import streamlit as st

from neuroscope.studio import checkpoint_files, model_files, state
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
    _saved_work(run)
    show(network_figure(run.observe(), report.health), "dashboard_network")


def _saved_work(run: TrainingSession) -> None:
    st.subheader("Save and open")
    save, load = st.columns(2, gap="large")
    save.caption(
        "A model is the network, to use or share. A checkpoint also remembers how "
        "training was going, so it can continue exactly where it stopped."
    )
    model, checkpoint = save.columns(2)
    model.download_button(
        "Save model",
        lambda: model_files.to_bytes(run),
        "model.nscope",
        disabled=not run.metrics,
        help="Train the network first",
        width="stretch",
    )
    checkpoint.download_button(
        "Save checkpoint",
        lambda: checkpoint_files.to_bytes(run),
        "run.nscheckpoint",
        disabled=not run.trainer.epoch,
        help="Train the network first",
        width="stretch",
    )
    file = load.file_uploader(
        "Open a saved model or checkpoint", type=["nscope", "nscheckpoint"]
    )
    if file and load.button("Open file"):
        try:
            if file.name.endswith(".nscheckpoint"):
                note = _open_checkpoint(file.getvalue(), run)
            else:
                note = _open_model(file.getvalue())
        except ValueError as error:
            load.error(f"Could not open this file. {error}")
            return
        st.toast(note)
        st.rerun()


def _open_model(data: bytes) -> str:
    opened = model_files.from_bytes(data, state.table())
    state.new_session(opened.config, network=opened.network)
    return opened.note


def _open_checkpoint(data: bytes, run: TrainingSession) -> str:
    opened = checkpoint_files.from_bytes(data, run.monitoring, state.table())
    state.use_session(opened)
    return f"Checkpoint opened at epoch {opened.trainer.epoch}."
