"""Diagnostic settings."""

import streamlit as st

from neuroscope.studio import state
from neuroscope.studio.config import MonitorConfig


def render() -> None:
    """Draw the page."""
    run = state.session()
    m = run.monitoring
    st.caption("Applying new settings starts the current network over.")
    with st.form("monitoring"):
        st.subheader("Collection")
        interval = st.number_input("Collect every N epochs", 1, 100, m.interval)
        sample = st.number_input("Diagnostic samples", 20, 5000, m.sample_size)
        st.subheader("Dead neurons")
        threshold = st.slider("Share of zero outputs", 0.5, 1.0, m.dead_threshold, 0.01)
        patience = st.number_input(
            "Consecutive diagnostic epochs", 1, 100, m.dead_patience
        )
        st.subheader("Weight outliers")
        outlier = st.number_input(
            "Robust score threshold",
            1.0,
            20.0,
            m.outlier_threshold,
            help="Higher values flag fewer neurons.",
        )
        if st.form_submit_button("Apply", type="primary"):
            state.new_session(
                run.config,
                MonitorConfig(interval, sample, threshold, patience, outlier),
            )
            st.success("Settings applied.")
