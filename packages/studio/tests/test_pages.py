"""Runs the real pages through Streamlit's test harness."""

import pytest
from streamlit.testing.v1 import AppTest

from neuroscope.studio import model_files
from neuroscope.studio.config import (
    PRESETS,
    DataConfig,
    LayerConfig,
    MonitorConfig,
    RunConfig,
)
from neuroscope.studio.session import TrainingSession

PAGES = (
    "dashboard",
    "builder",
    "training",
    "playback",
    "inspector",
    "diagnostics",
    "experiments",
    "datasets",
    "settings",
)


def page(name: str, session: TrainingSession | None = None) -> AppTest:
    app = AppTest.from_string(
        f"from neuroscope.studio.views import {name}\n{name}.render()",
        default_timeout=30,
    )
    if session:
        app.session_state["session"] = session
    return app.run()


@pytest.fixture(scope="module")
def dead() -> TrainingSession:
    run = TrainingSession(PRESETS["Dead neurons"][1], MonitorConfig())
    run.start()
    run.advance(seconds=60)
    return run


@pytest.mark.parametrize("name", PAGES)
def test_page_renders_before_training(name: str) -> None:
    assert not page(name).exception


@pytest.mark.parametrize("name", PAGES)
def test_page_renders_after_training(name: str, dead: TrainingSession) -> None:
    assert not page(name, dead).exception


def button(app: AppTest, label: str):  # type: ignore[no-untyped-def]
    return next(b for b in app.button if b.label == label)


def test_training_controls() -> None:
    app = page("training")
    button(app, "Start").click().run()
    run = app.session_state["session"]
    assert run.trainer.epoch > 0
    if not run.trainer.finished:
        button(app, "Pause").click().run()
        epoch = run.trainer.epoch
        app.run()
        assert run.trainer.epoch == epoch
        button(app, "Stop").click().run()
    assert run.trainer.finished
    button(app, "Reset").click().run()
    assert app.session_state["session"].trainer.epoch == 0
    assert not app.exception


def test_diagnostics_explains_dead_neurons(dead: TrainingSession) -> None:
    app = page("diagnostics", dead)
    tiles = {m.label: m.value for m in app.metric}
    assert int(tiles["Dead"]) > 0
    assert any("output zero for 100.0%" in m.value for m in app.markdown)


def test_ablation_of_flagged_neurons(dead: TrainingSession) -> None:
    app = page("experiments", dead)
    button(app, "Choose flagged neurons").click().run()
    assert not app.exception
    assert "Predictions that changed class" in {m.label for m in app.metric}
    button(app, "Measure all").click().run()
    assert not app.exception


def test_builder_creates_the_configured_network() -> None:
    app = page("builder")
    next(n for n in app.number_input if n.label == "Hidden layers").set_value(1).run()
    app.number_input(key="units_0").set_value(5).run()
    button(app, "Create network").click().run()
    assert not app.exception
    network = app.session_state["session"].network
    assert [layer.units for layer in network.layers] == [5, 1]


def test_builder_offers_only_losses_that_work() -> None:
    app = page("builder")
    menu = next(s for s in app.selectbox if s.label == "Loss")
    for option in menu.options:
        RunConfig(loss=option)


@pytest.fixture(scope="module")
def reopened(dead: TrainingSession) -> TrainingSession:
    opened = model_files.from_bytes(model_files.to_bytes(dead))
    return TrainingSession(opened.config, MonitorConfig(), opened.network)


@pytest.mark.parametrize("name", PAGES)
def test_page_renders_for_a_reopened_model(
    name: str, reopened: TrainingSession
) -> None:
    app = page(name, reopened)
    assert not app.exception
    assert not any("No results yet" in i.value for i in app.info)


def test_playback_plays_pauses_and_steps(dead: TrainingSession) -> None:
    app = page("playback", dead)
    tiles = {m.label: m.value for m in app.metric}
    assert tiles["Epoch"] == "0 / 100"
    button(app, "Forward").click().run()
    assert app.session_state["frame"] == 1
    button(app, "Play").click().run()
    assert app.session_state["frame"] > 1
    assert not app.select_slider  # It could report an old position while moving.
    button(app, "Pause").click().run()
    paused = app.session_state["frame"]
    app.run()
    assert app.session_state["frame"] == paused
    app.select_slider[0].set_value(100).run()
    tiles = {m.label: m.value for m in app.metric}
    assert tiles["Epoch"] == "100 / 100"
    assert tiles["Flagged neurons"] == str(len(dead.monitor.report().flagged_neurons()))
    button(app, "Play").click().run()  # At the end, it starts again.
    assert 0 < app.session_state["frame"] < 100
    assert not app.exception
    assert dead.trainer.epoch == 100


def test_playback_stops_at_the_end(dead: TrainingSession) -> None:
    app = page("playback", dead)
    app.select_slider[0].set_value(99).run()
    button(app, "Play").click().run()
    app.run()
    assert app.session_state["frame"] == 100
    assert not app.session_state["playing"]


def test_whole_numbers_from_a_file_work_in_decimal_controls() -> None:
    config = RunConfig(
        data=DataConfig(noise=0), hidden=(LayerConfig(4, bias_init=1),), learning_rate=1
    )
    run = TrainingSession(config, MonitorConfig())
    assert not page("builder", run).exception
    assert not page("datasets", run).exception
