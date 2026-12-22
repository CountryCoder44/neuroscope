"""Overview of the current run, and ready-made starting points."""

import streamlit as st

from neuroscope.studio import state
from neuroscope.studio.charts.network import network_figure
from neuroscope.studio.components import metric_row, number, show
from neuroscope.studio.config import PRESETS


def render() -> None:
    """Draw the page."""
    run = state.session()
    report = run.monitor.report()
    metric_row(
        {
            "Status": run.status,
            "Epoch": f"{run.trainer.epoch} / {run.config.epochs}",
            "Val. accuracy": number(run.metrics.get("val_accuracy"), True),
            "Val. loss": number(run.metrics.get("val_loss")),
            "Flagged neurons": len(report.flagged_neurons()),
            "Parameters": f"{run.network.parameter_count:,}",
        }
    )
    st.subheader("Start from an example")
    st.caption("Loading an example replaces the current run.")
    for column, (name, (description, config)) in zip(
        st.columns(len(PRESETS)), PRESETS.items(), strict=True
    ):
        with column.container(border=True):
            st.markdown(f"**{name}**")
            st.caption(description)
            if st.button("Load", key=f"load_{name}"):
                state.new_session(config)
                st.toast(f"Loaded {name}. Open Training to start it.")
                st.rerun()
    show(network_figure(run.observe(), report.health), "dashboard_network")
