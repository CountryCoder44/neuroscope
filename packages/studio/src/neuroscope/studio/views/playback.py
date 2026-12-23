"""Replay a run, epoch by epoch, from recorded parameters."""

import streamlit as st

from neuroscope.studio import state
from neuroscope.studio.charts import training as charts
from neuroscope.studio.charts.heatmap import activation_heatmap
from neuroscope.studio.charts.network import network_figure
from neuroscope.studio.charts.predictions import predictions
from neuroscope.studio.components import accuracy, metric_row, number, show
from neuroscope.studio.replay import Replay

SECONDS_PER_STEP = 0.6
_MOVES = "playback_moves"
#: About how many steps a whole run takes at each speed.
SPEEDS = {"Slow": 80, "Normal": 40, "Fast": 15}


def render() -> None:
    """Draw the page. Only the fragment reruns during playback."""
    run = state.session()
    if not run.recording.started:
        st.info("Nothing is recorded yet. Train this network on the Training page.")
        return
    moving = state.playing()
    st.fragment(_player, run_every=SECONDS_PER_STEP if moving else None)(moving)


def _player(moving: bool) -> None:
    replay = state.replay()
    last = len(replay.frames) - 1
    index = min(state.frame(), last)
    if moving and state.playing():
        step = max(1, round(last / SPEEDS[st.session_state.get("speed") or "Normal"]))
        index = min(index + step, last)
        if index == last:
            state.set_playing(False)
    state.show_frame(index)
    _controls(replay, index, last)
    if state.playing() != moving:
        st.rerun()  # Redraw the whole page, which starts or ends the timer.
    _frame(replay, index)


def _controls(replay: Replay, index: int, last: int) -> None:
    play, back, forward, speed, _ = st.columns([1, 1, 1, 2, 2])
    moving = state.playing()
    play.button(
        "Pause" if moving else "Play",
        type="primary",
        width="stretch",
        on_click=_toggle,
        args=(index, last),
    )
    back.button(
        "Back", disabled=index == 0, width="stretch", on_click=_go, args=(index - 1,)
    )
    forward.button(
        "Forward",
        disabled=index == last,
        width="stretch",
        on_click=_go,
        args=(index + 1,),
    )
    speed.segmented_control(
        "Speed",
        list(SPEEDS),
        default="Normal",
        key="speed",
        label_visibility="collapsed",
    )
    if moving:
        epoch = replay.frames[index].epoch
        st.progress(index / last, f"Epoch {epoch}. Pause to choose an epoch.")
    else:
        _slider(replay, index)
    interval = replay.run.recording.interval
    if interval > 1:
        st.caption(f"To save memory, this run was recorded every {interval} epochs.")


def _slider(replay: Replay, index: int) -> None:
    """Choose an epoch by hand.

    The browser may report a slider's old position after Python moves it, which
    would look like a drag. So whenever a button or playback moves it, a new
    slider takes its place, and reports from the old one are ignored.
    """
    epochs = [f.epoch for f in replay.frames]
    key = f"playback_epoch_{st.session_state.get(_MOVES, 0)}_{epochs[-1]}"
    st.select_slider(
        "Epoch",
        epochs,
        epochs[index],
        key=key,
        on_change=lambda: state.show_frame(epochs.index(st.session_state[key])),
        help="Epoch 0 is the network before training.",
    )


def _replace_slider() -> None:
    st.session_state[_MOVES] = st.session_state.get(_MOVES, 0) + 1


def _toggle(index: int, last: int) -> None:
    _replace_slider()
    if not state.playing() and index == last:
        state.show_frame(0)
    state.set_playing(not state.playing())


def _go(index: int) -> None:
    _replace_slider()
    state.set_playing(False)
    state.show_frame(index)


def _frame(replay: Replay, index: int) -> None:
    run, frame = replay.run, replay.frames[index]
    network = replay.network(index)
    training = network.evaluate(run.data.X_train, run.data.y_train)
    validation = network.evaluate(run.data.X_val, run.data.y_val)
    metric_row(
        {
            "Epoch": f"{frame.epoch} / {run.recording.epoch}",
            "Training loss": number(training["loss"]),
            "Validation loss": number(validation["loss"]),
            **accuracy(run, "Validation accuracy", validation.get("accuracy")),
            "Flagged neurons": frame.flagged,
        }
    )
    left, right = st.columns(2)
    with left:
        show(predictions(network, run.data), "playback_boundary")
    with right:
        curve = charts.metric(run.trainer.history, "loss", frame.epoch)
        show(curve.update_layout(height=420), "playback_loss")
    mode = st.segmented_control(
        "View",
        ("Health", "Activation", "Weight"),
        default="Health",
        key="playback_view",
    )
    observation = network.inspect(run.data.X_val)
    show(
        network_figure(observation, frame.health, mode or "Health", view=replay.view),
        "playback_network",
    )
    layers = network.layer_info()
    layer = st.selectbox(
        "Layer",
        range(len(layers)),
        format_func=lambda i: f"{i} · {charts.layer_label(layers[i].name)}",
        key="playback_layer",
    )
    show(
        activation_heatmap(
            network.inspect(replay.samples).layers[layer].activations,
            replay.labels,
            layers[layer],
            run.data.class_names,
            (replay.lows[layer], replay.highs[layer]),
        ),
        "playback_heatmap",
    )
    st.caption(
        "Colors and line widths use the same scale at every epoch, so frames can be "
        "compared. Each column of the heatmap is one validation sample."
    )
