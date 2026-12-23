"""Compare runs, and measure what individual neurons contribute."""

from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from neuroscope.contracts import FloatArray, NeuronRef
from neuroscope.monitor.ablation import (
    AblationResult,
    AblationStudy,
    export_csv,
    export_json,
)
from neuroscope.studio import state, theme
from neuroscope.studio.charts.training import LAYER_COLORS
from neuroscope.studio.components import (
    export_buttons,
    metric_row,
    needs_training,
    number,
    show,
)
from neuroscope.studio.session import TrainingSession
from neuroscope.studio.views import designs

MAX_RUNS = len(LAYER_COLORS)


def render() -> None:
    """Draw the page."""
    ablation, comparison, networks = st.tabs(
        ["Disable neurons", "Compare runs", "Compare designs"]
    )
    with ablation:
        _ablation(state.session())
    with comparison:
        _comparison(state.session())
    with networks:
        designs.render()


def _ablation(run: TrainingSession) -> None:
    st.caption(
        "Disabling a neuron replaces its output with zero for one prediction. "
        "The network itself is never changed."
    )
    if needs_training(run):
        return
    layers = run.network.layer_info()
    hidden = [
        NeuronRef(layer.index, j)
        for layer in layers
        if not layer.is_output
        for j in range(layer.units)
    ]
    if not hidden:
        st.info("This network has no hidden neurons to disable.")
        return
    flagged = tuple(r for r in run.monitor.report().flagged_neurons() if r in hidden)
    left, right, _ = st.columns([1, 1, 3])
    if left.button("Choose flagged neurons", disabled=not flagged):
        state.set_disabled(flagged)
        st.rerun()
    if right.button("Clear", disabled=not state.disabled()):
        state.set_disabled(())
        st.rerun()
    chosen = tuple(
        st.multiselect(
            "Neurons to disable",
            hidden,
            state.disabled(),
            format_func=lambda r: f"Layer {r.layer}, neuron {r.neuron}",
        )
    )
    if chosen != state.disabled():
        state.set_disabled(chosen)
        st.rerun()
    study = AblationStudy(
        run.network,
        run.data.X_val,
        _targets(run),
        loss=run.network.loss.value,
        task=run.data.task,
    )
    if chosen:
        result = study.ablate(chosen)
        _result(run, result)
        export_buttons(
            f"ablation_selected_epoch_{run.trainer.epoch}", partial(_write, [result])
        )
    st.subheader("Every hidden neuron, one at a time")
    if st.button("Measure all"):
        state.set_measured(study.ablate_each())
    measured = state.measured()
    if measured:
        st.dataframe([_row(r) for r in measured], hide_index=True)
        export_buttons(
            f"ablation_each_epoch_{run.trainer.epoch}", partial(_write, measured)
        )


def _write(results: Sequence[AblationResult], path: Path) -> None:
    export = export_json if path.suffix == ".json" else export_csv
    export(results, path)


def _targets(run: TrainingSession) -> FloatArray:
    """Return validation targets in the shape the loss function needs."""
    y = run.data.y_val
    if run.data.task != "multiclass":
        return y
    rows: FloatArray = np.eye(len(run.data.class_names))[y[:, 0].astype(int)]
    return rows


def _result(run: TrainingSession, result: AblationResult) -> None:
    loss = f"{number(result.baseline_loss)} → {number(result.ablated_loss)}"
    if run.classifies:
        tiles = {
            "Validation accuracy": f"{number(result.baseline_accuracy, True)} → "
            f"{number(result.ablated_accuracy, True)}",
            "Validation loss": loss,
            "Predictions that changed class": number(
                result.class_change_fraction, True
            ),
            "Confidence": f"{number(result.baseline_confidence, True)} → "
            f"{number(result.ablated_confidence, True)}",
        }
    else:
        tiles = {
            "Validation loss": loss,
            "Mean prediction change": number(result.mean_absolute_prediction_change),
        }
    metric_row(tiles)
    for warning in result.warnings:
        st.caption(f"Note: {warning}")


def _row(result: AblationResult) -> dict[str, object]:
    (ref,) = result.neurons
    row = {
        "Layer": ref.layer,
        "Neuron": ref.neuron,
        "Accuracy change": result.accuracy_delta,
        "Loss change": result.loss_delta,
        "Mean prediction change": result.mean_absolute_prediction_change,
        "Classes changed": result.class_change_fraction,
    }
    return {k: v for k, v in row.items() if v is not None}


def _comparison(run: TrainingSession) -> None:
    runs = state.saved_runs()
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    name = left.text_input("Name", f"Run {len(runs) + 1}")
    if right.button(
        "Save current run",
        disabled=not run.trainer.epoch or len(runs) >= MAX_RUNS,
        help=f"Up to {MAX_RUNS} runs, kept until you close Studio",
    ):
        runs.append(
            state.SavedRun(
                name=name,
                config=run.config,
                epochs=run.trainer.epoch,
                metrics=dict(run.metrics),
                val_loss=run.trainer.history["val_loss"],
                flagged=len(run.monitor.report().flagged_neurons()),
            )
        )
        st.rerun()
    if not runs:
        st.info("Train a network, then save it here to compare it with others.")
        return
    st.dataframe(
        [
            {
                "Name": r.name,
                "Dataset": r.config.data.label,
                "Hidden layers": ", ".join(
                    f"{h.units} {h.activation}" for h in r.config.hidden
                ),
                "Optimizer": r.config.optimizer,
                "Learning rate": r.config.learning_rate,
                "Loss function": r.config.loss,
                "Epochs": r.epochs,
                "Validation accuracy": number(r.metrics.get("val_accuracy"), True),
                "Validation loss": r.metrics.get("val_loss"),
                "Flagged neurons": r.flagged,
            }
            for r in runs
        ],
        hide_index=True,
    )
    if len({(r.config.data, r.config.loss) for r in runs}) > 1:
        st.caption(
            "These runs use different data or loss functions, so their losses are "
            "not directly comparable."
        )
    figure = go.Figure()
    for r, color in zip(runs, LAYER_COLORS, strict=False):
        figure.add_scatter(
            x=list(range(1, len(r.val_loss) + 1)),
            y=r.val_loss,
            name=r.name,
            mode="lines",
            line={"color": color, "width": 2},
        )
    figure.update_layout(hovermode="x unified", showlegend=True)
    figure.update_xaxes(title="Epoch")
    show(theme.style(figure, "Validation loss"), "comparison")
