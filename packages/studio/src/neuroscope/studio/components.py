"""Interface pieces used by several pages."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from neuroscope.contracts import Anomaly
from neuroscope.studio import state, theme
from neuroscope.studio.session import TrainingSession
from neuroscope.studio.tasks import dataset_label

CSS = f"""
<style>
.block-container {{ padding-top: 3rem; max-width: 1400px; }}
h1 {{ font-size: 1.7rem !important; }}
h2 {{ font-size: 1.25rem !important; }}
h3 {{ font-size: 1.05rem !important; }}
[data-testid="stMetric"] {{
    background: {theme.SURFACE};
    border: 1px solid {theme.GRID};
    border-radius: 8px;
    padding: 0.7rem 0.9rem;
}}
[data-testid="stMetricLabel"] p {{ white-space: normal; line-height: 1.2; }}
[data-testid="stMetricValue"] {{ font-size: 1.35rem; }}
</style>
"""


def show(figure: go.Figure, key: str) -> None:
    """Display a figure that needs no selection."""
    st.plotly_chart(
        figure, key=key, theme=None, width="stretch", config={"displaylogo": False}
    )


def metric_row(values: dict[str, Any]) -> None:
    """Display labelled values side by side."""
    for column, (label, value) in zip(
        st.columns(len(values)), values.items(), strict=True
    ):
        column.metric(label, value)


def number(value: float | None, percent: bool = False) -> str:
    """Format a metric, using a dash when it is not available."""
    if value is None or value != value:
        return "-"
    return f"{value:.1%}" if percent else f"{value:.4g}"


def accuracy(run: TrainingSession, label: str, value: float | None) -> dict[str, str]:
    """Return an accuracy tile, or nothing when predicting numbers."""
    return {label: number(value, True)} if run.classifies else {}


def sidebar_status() -> None:
    """Show the current run on every page."""
    run = state.session()
    with st.sidebar:
        st.caption(f"Current run: {dataset_label(run.data.name)}")
        st.caption(f"{run.status} · epoch {run.trainer.epoch} of {run.config.epochs}")


def needs_training(run: TrainingSession) -> bool:
    """Explain what to do, and return true, when there are no results yet."""
    if run.monitor.history:
        return False
    st.info("No results yet. Start training on the Training page.")
    return True


def location(anomaly: Anomaly) -> str:
    """Describe where an anomaly is."""
    if anomaly.layer is None:
        return "Whole network"
    if anomaly.neuron is None:
        return f"Layer {anomaly.layer}"
    return f"Layer {anomaly.layer}, neuron {anomaly.neuron}"


def anomaly_details(anomaly: Anomaly, expanded: bool = False) -> None:
    """Show an anomaly's explanation, evidence, and suggestions."""
    look = theme.severity_style(anomaly.severity)
    name = anomaly.detector.replace("_", " ").capitalize()
    ended = "" if anomaly.active else f" · recovered at epoch {anomaly.recovered_epoch}"
    title = f"{look.icon} {look.label} · {name} · {location(anomaly)}{ended}"
    with st.expander(title, expanded=expanded):
        st.write(anomaly.explanation)
        st.caption(
            f"Began at epoch {anomaly.first_epoch} and held for {anomaly.duration} "
            f"diagnostic epochs. Observed {anomaly.observed:.4g}; expected "
            f"{anomaly.expected}."
        )
        left, right = st.columns(2)
        left.markdown("**Possible causes**")
        left.markdown("\n".join(f"- {c}" for c in anomaly.contributing_factors))
        right.markdown("**Things to try**")
        right.markdown("\n".join(f"- {a}" for a in anomaly.suggested_actions))
        st.dataframe(
            [
                {"Evidence": k.replace("_", " "), "Value": v}
                for k, v in anomaly.evidence.items()
            ],
            hide_index=True,
        )


def export_buttons(name: str, write: Callable[[Path], None]) -> None:
    """Offer JSON and CSV downloads. ``write`` chooses the format by suffix."""
    for column, suffix in zip(st.columns([1, 1, 4]), ("json", "csv"), strict=False):
        column.download_button(
            f"Export {suffix.upper()}",
            partial(file_bytes, write, suffix),
            f"{name}.{suffix}",
            key=f"export_{name}_{suffix}",
            on_click="ignore",
        )


def file_bytes(write: Callable[[Path], None], suffix: str) -> bytes:
    """Return what ``write`` puts in a file with this suffix."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"export.{suffix}"
        write(path)
        return path.read_bytes()
