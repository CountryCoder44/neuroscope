"""Explore the network and the statistics of single neurons."""

from typing import Any

import streamlit as st

from neuroscope.contracts import NeuronRef
from neuroscope.studio import state, theme
from neuroscope.studio.charts import neuron as charts
from neuroscope.studio.charts.heatmap import activation_heatmap
from neuroscope.studio.charts.layout import MAX_PER_LAYER
from neuroscope.studio.charts.network import MODES, network_figure
from neuroscope.studio.components import (
    anomaly_details,
    metric_row,
    needs_training,
    number,
    show,
)
from neuroscope.studio.replay import heatmap_samples
from neuroscope.studio.session import TrainingSession

HISTORIES = {
    "zero_fraction": "Share of zero outputs",
    "activation_mean": "Mean activation",
    "parameter_gradient_norm": "Parameter gradient norm",
    "incoming_weight_norm": "Incoming weight norm",
}


def render() -> None:
    """Draw the page."""
    run = state.session()
    mode = st.segmented_control("View", MODES, default="Health") or "Health"
    figure = network_figure(
        run.observe(),
        run.monitor.report().health,
        mode,
        state.selected(),
        state.disabled(),
    )
    event = st.plotly_chart(
        figure,
        key="inspector_network",
        theme=None,
        width="stretch",
        on_select="rerun",
        selection_mode="points",
        config={"displaylogo": False},
    )
    _apply_click(event)
    if any(layer.units > MAX_PER_LAYER for layer in run.network.layer_info()):
        st.caption(
            f"Large layers show {MAX_PER_LAYER} neurons: the selected one, flagged "
            "ones, then those with the largest incoming weights."
        )
    ref = _picker(run)
    _details(run, ref)


def _apply_click(event: Any) -> None:
    """Select a clicked neuron, once per click.

    The chart keeps reporting its last click on every rerun, so a click is
    applied only when it differs from the previous one.
    """
    points = event.selection.points
    data = points[0].get("customdata") if points else None
    clicked = NeuronRef(int(data[0]), int(data[1])) if data else None
    if clicked != st.session_state.get("last_click"):
        st.session_state["last_click"] = clicked
        if clicked:
            state.select(clicked)
            st.rerun()


def _picker(run: TrainingSession) -> NeuronRef:
    """Choose a neuron without the chart, for example by keyboard."""
    layers = run.network.layer_info()
    ref = state.selected()
    left, right = st.columns(2)
    layer = left.selectbox(
        "Layer",
        range(len(layers)),
        ref.layer,
        format_func=lambda i: f"{i} · {layers[i].name.replace('_', ' ')}",
        help="Numbering starts at 0, as in the Python API.",
    )
    units = layers[layer].units
    neuron = right.selectbox(
        "Neuron", range(units), ref.neuron if ref.neuron < units else 0
    )
    chosen = NeuronRef(layer, neuron)
    if chosen != ref:
        state.select(chosen)
        st.rerun()
    return chosen


def _details(run: TrainingSession, ref: NeuronRef) -> None:
    if needs_training(run):
        return
    report = run.monitor.report()
    snapshots = list(run.monitor.history)
    stats = snapshots[-1].layers[ref.layer]
    s = stats.neuron(ref.neuron)
    look = theme.health_style(report.health[ref])
    st.subheader(f"Layer {ref.layer}, neuron {ref.neuron} · {look.icon} {look.label}")
    metric_row(
        {
            "Activation function": stats.info.activation,
            "Mean activation": number(s["activation_mean"]),
            "Activation variance": number(s["activation_variance"]),
            "Zero outputs": number(s["zero_fraction"], True),
            "Gradient norm": number(s["parameter_gradient_norm"]),
            "Bias": number(s["bias"]),
        }
    )
    st.caption(
        f"Measured at epoch {snapshots[-1].epoch} on the fixed diagnostic sample."
    )
    anomalies = report.for_neuron(ref)
    for i, anomaly in enumerate(reversed(anomalies)):
        anomaly_details(anomaly, expanded=i == 0 and anomaly.active)
    if not stats.info.is_output and st.button("Test what happens without this neuron"):
        state.set_disabled((ref,))
        st.toast("Neuron chosen. Open Experiments to see the effect.")

    for pair in (list(HISTORIES)[:2], list(HISTORIES)[2:]):
        for column, name in zip(st.columns(2), pair, strict=True):
            with column:
                show(charts.history(snapshots, ref, name, HISTORIES[name]), name)
    _weights(run, ref)
    samples, labels = heatmap_samples(run)
    layer = run.network.inspect(samples).layers[ref.layer]
    show(
        activation_heatmap(layer.activations, labels, layer.info, run.data.class_names),
        "heatmap",
    )
    with st.expander("All statistics"):
        st.dataframe(
            [{"Statistic": k.replace("_", " "), "Value": v} for k, v in s.items()],
            hide_index=True,
        )


def _weights(run: TrainingSession, ref: NeuronRef) -> None:
    incoming = run.network.weights[ref.layer][:, ref.neuron]
    if ref.layer:
        names = [f"n{i}" for i in range(len(incoming))]
    else:  # Matches the diagram's labels, plus the name if it has a real one.
        features = list(enumerate(run.data.feature_names, 1))
        named = any(name not in ("x", f"x{i}") for i, name in features)
        if named and len(features) <= 4:
            names = [f"x{i}<br>{name.removesuffix(' (cm)')}" for i, name in features]
        else:
            names = [f"x{i}" for i, _ in features]
        if named:
            st.text("Inputs: " + ", ".join(f"x{i} = {name}" for i, name in features))
    left, right = st.columns(2)
    with left:
        show(charts.weights(incoming, names, "Incoming weights"), "incoming")
    if ref.layer + 1 < len(run.network.weights):
        outgoing = run.network.weights[ref.layer + 1][ref.neuron]
        names = [f"n{i}" for i in range(len(outgoing))]
        with right:
            show(charts.weights(outgoing, names, "Outgoing weights"), "outgoing")
