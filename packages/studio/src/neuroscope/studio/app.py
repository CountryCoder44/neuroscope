"""Streamlit entry point. Start it with ``neuroscope-studio``."""

# Streamlit runs each rerun in its own thread, and Plotly uses pandas as soon as
# it appears in sys.modules. Importing it first makes every thread wait until it
# is fully loaded, instead of failing on a half-initialized module.
import pandas  # noqa: F401
import streamlit as st

from neuroscope.studio.components import CSS, sidebar_status
from neuroscope.studio.views import (
    builder,
    dashboard,
    datasets,
    diagnostics,
    experiments,
    inspector,
    playback,
    settings,
    training,
)

PAGES = (
    ("Dashboard", "dashboard", dashboard.render),
    ("Network Builder", "account_tree", builder.render),
    ("Training", "show_chart", training.render),
    ("Playback", "slow_motion_video", playback.render),
    ("Network Inspector", "hub", inspector.render),
    ("Diagnostics", "stethoscope", diagnostics.render),
    ("Experiments", "science", experiments.render),
    ("Datasets", "scatter_plot", datasets.render),
    ("Settings", "settings", settings.render),
)

st.set_page_config(page_title="NeuroScope Studio", page_icon="🔬", layout="wide")
st.html(CSS)
page = st.navigation(
    [
        st.Page(
            render,
            title=title,
            icon=f":material/{icon}:",
            url_path=title.lower().replace(" ", "-"),
            default=title == "Dashboard",
        )
        for title, icon, render in PAGES
    ]
)
sidebar_status()
st.title(page.title)
page.run()
