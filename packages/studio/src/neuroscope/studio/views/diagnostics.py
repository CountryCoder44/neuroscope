"""Everything Monitor has flagged."""

import tempfile
from collections import Counter
from functools import partial
from pathlib import Path

import streamlit as st

from neuroscope.contracts import HealthState, Severity
from neuroscope.monitor import Monitor
from neuroscope.studio import state, theme
from neuroscope.studio.charts.neuron import anomaly_timeline
from neuroscope.studio.components import (
    anomaly_details,
    location,
    metric_row,
    needs_training,
    show,
)

DETAIL_LIMIT = 20


def render() -> None:
    """Draw the page."""
    run = state.session()
    if needs_training(run):
        return
    report = run.monitor.report()
    states = [h.state for h in report.health.values()]
    metric_row(
        {
            "Monitored neurons": len(states),
            "Healthy": states.count(HealthState.HEALTHY),
            "Flagged neurons": len(report.flagged_neurons()),
            "Critical": sum(a.severity is Severity.CRITICAL for a in report.active),
            "Anomaly events": len(report.anomalies),
        }
    )
    found = Counter(a.detector for a in report.active)
    metric_row(
        {
            "Dead": found["dead_neuron"],
            "Saturated": found["saturated_neuron"],
            "Inactive": found["inactive_neuron"],
            "Potentially redundant": found["redundant_neuron"],
        }
    )
    metric_row(
        {
            "Dominant": found["dominant_neuron"],
            "Unstable": found["unstable_neuron"],
            "Weight outliers": found["weight_outlier"],
            "Gradient anomalies": found["vanishing_gradient"]
            + found["exploding_gradient"],
        }
    )
    st.caption(
        "Flagged neurons are counted once each. Events include every separate "
        "occurrence, including recovered ones. Informational "
        "notes do not flag a neuron. A flag is a reason to look, not proof that "
        "something is wrong."
    )
    if HealthState.INSUFFICIENT_DATA in states:
        st.info(
            "Some neurons cannot be judged yet. Activation checks need at least "
            f"{run.monitor.min_samples} training samples and several epochs."
        )
    epochs = [s.epoch for s in run.monitor.history]
    show(anomaly_timeline(report.anomalies, epochs), "timeline")

    left, right = st.columns([3, 1])
    severities = left.multiselect(
        "Severity",
        list(Severity),
        list(Severity),
        format_func=lambda s: theme.severity_style(s).label,
    )
    recovered = right.toggle("Include recovered", value=True)
    chosen = [
        a
        for a in sorted(report.anomalies, key=lambda a: (not a.active, -a.severity))
        if a.severity in severities and (recovered or a.active)
    ]
    if chosen:
        st.dataframe(
            [
                {
                    "Severity": f"{theme.severity_style(a.severity).icon} "
                    f"{theme.severity_style(a.severity).label}",
                    "Detector": a.detector.replace("_", " "),
                    "Location": location(a),
                    "State": "Active" if a.active else "Recovered",
                    "First epoch": a.first_epoch,
                    "Last epoch": a.epoch,
                    "Duration": a.duration,
                    "Observed": a.observed,
                    "Threshold": a.threshold,
                }
                for a in chosen
            ],
            hide_index=True,
        )
        for anomaly in chosen[:DETAIL_LIMIT]:
            anomaly_details(anomaly)
        if len(chosen) > DETAIL_LIMIT:
            st.caption(f"Details are shown for the first {DETAIL_LIMIT}.")
    else:
        st.success("No anomalies match.")
    _export(run.monitor)


def _export(monitor: Monitor) -> None:
    for column, suffix in zip(st.columns([1, 1, 4]), ("json", "csv"), strict=False):
        column.download_button(
            f"Export {suffix.upper()}",
            partial(_exported, monitor, suffix),
            f"diagnostics.{suffix}",
        )


def _exported(monitor: Monitor, suffix: str) -> bytes:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"diagnostics.{suffix}"
        monitor.export(path)
        return path.read_bytes()
