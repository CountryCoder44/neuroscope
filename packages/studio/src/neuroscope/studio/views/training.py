"""Run training and watch it live."""

import numpy as np
import streamlit as st

from neuroscope.studio import state
from neuroscope.studio.charts import training as charts
from neuroscope.studio.charts.predictions import predictions
from neuroscope.studio.components import accuracy, metric_row, number, show
from neuroscope.studio.session import Status, TrainingSession

REFRESH_SECONDS = 0.5


def render() -> None:
    """Draw the page.

    Only the live fragment reruns during training, so the rest of the page
    stays responsive. The refresh timer runs only while training does.
    """
    running = state.session().status is Status.RUNNING
    st.fragment(_live, run_every=REFRESH_SECONDS if running else None)()


def _live() -> None:
    run = state.session()
    was_running = run.status is Status.RUNNING
    run.advance()
    if was_running and run.status is not Status.RUNNING:
        st.rerun()  # Redraw the whole page, which also ends the timer.
    _controls(run)
    st.progress(run.trainer.epoch / run.config.epochs)
    if run.resumed_from:
        st.caption(
            f"Resumed at epoch {run.resumed_from}. Diagnostics and playback cover "
            "only the epochs since then."
        )
    if run.trainer.history.stop_reason:
        st.caption(run.trainer.history.stop_reason)
    m = run.metrics
    metric_row(
        {
            "Epoch": f"{run.trainer.epoch} / {run.config.epochs}",
            "Training loss": number(m.get("loss")),
            "Validation loss": number(m.get("val_loss")),
            **accuracy(run, "Training accuracy", m.get("accuracy")),
            **accuracy(run, "Validation accuracy", m.get("val_accuracy")),
        }
    )
    if run.data.target_scale != 1:
        st.caption(
            "The target is scaled, so a loss of 1 is about what always predicting "
            "the average would give."
        )
    batches = -(-len(run.data.X_train) // run.config.batch_size)
    metric_row(
        {
            "Learning rate": number(run.config.learning_rate),
            "Batches per epoch": batches,
            "Training time": f"{run.training_seconds:.1f} s",
            "Active anomalies": len(run.monitor.report().active),
            "Parameters": f"{run.network.parameter_count:,}",
        }
    )
    _charts(run)


def _controls(run: TrainingSession) -> None:
    status = run.status
    started = status is Status.PAUSED
    a, b, c, d, _ = st.columns([1, 1, 1, 1, 4])
    if a.button(
        "Resume" if started else "Start",
        type="primary",
        disabled=status in (Status.RUNNING, Status.FINISHED),
        width="stretch",
    ):
        run.start()
        st.rerun()
    if b.button("Pause", disabled=status is not Status.RUNNING, width="stretch"):
        run.pause()
        st.rerun()
    if c.button(
        "Stop",
        disabled=status in (Status.READY, Status.FINISHED),
        help="End this run and keep its results",
        width="stretch",
    ):
        run.stop()
        st.rerun()
    if d.button("Reset", help="Start over with a new network", width="stretch"):
        state.new_session(run.config)
        st.rerun()


def _charts(run: TrainingSession) -> None:
    history = run.trainer.history
    if not history.epochs:
        st.info(
            "This saved model is ready to explore. Press Start to train it further."
            if run.metrics
            else "Press Start to begin training."
        )
        return
    left, right = st.columns(2)
    with left:
        show(charts.metric(history, "loss"), "loss")
        show(predictions(run.network, run.data), "boundary")
    with right:
        if history["accuracy"]:
            show(charts.metric(history, "accuracy"), "accuracy")
        show(charts.gradient_flow(list(run.monitor.history)), "gradients")
    if run.status is Status.RUNNING:
        st.caption("Weight and activation distributions appear when training pauses.")
        return
    weights = np.concatenate([w.ravel() for w in run.network.weights])
    hidden = [o.activations.ravel() for o in run.observe().layers[:-1]]
    left, right = st.columns(2)
    with left:
        show(charts.distribution(weights, "Weights, all layers"), "weights")
    if hidden:
        with right:
            show(
                charts.distribution(
                    np.concatenate(hidden), "Hidden activations on validation data"
                ),
                "activations",
            )
