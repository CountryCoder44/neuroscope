"""Stopping a run in Studio and continuing it later."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from neuroscope.core.checkpoints import read_metadata
from neuroscope.core.tables import read_csv
from neuroscope.studio import checkpoint_files
from neuroscope.studio.config import (
    DataConfig,
    LayerConfig,
    MonitorConfig,
    RunConfig,
    TableConfig,
)
from neuroscope.studio.session import Status, TrainingSession

SMALL = RunConfig(
    data=DataConfig(samples=60), hidden=(LayerConfig(4),), epochs=12, batch_size=16
)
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


def trained(config: RunConfig, epochs: int) -> TrainingSession:
    run = TrainingSession(config, MonitorConfig())
    run.start()
    while run.trainer.epoch < epochs:
        run.advance(seconds=0)
    run.pause()
    return run


def reopened(run: TrainingSession, interval: int = 1) -> TrainingSession:
    data = checkpoint_files.to_bytes(run)
    return checkpoint_files.from_bytes(data, MonitorConfig(interval=interval))


def page(name: str, run: TrainingSession) -> AppTest:
    app = AppTest.from_string(
        f"from neuroscope.studio.views import {name}\n{name}.render()",
        default_timeout=30,
    )
    app.session_state["session"] = run
    return app.run()


@pytest.mark.parametrize("optimizer", ["sgd", "momentum", "adam"])
@pytest.mark.parametrize("name", ["two_moons", "iris", "sine"])
def test_resumed_run_matches_one_that_never_stopped(name: str, optimizer: str) -> None:
    config = replace(SMALL, optimizer=optimizer).with_data(DataConfig(name, 60))
    unbroken = trained(config, 12)
    run = reopened(trained(config, 5))
    assert (run.status, run.trainer.epoch) == (Status.PAUSED, 5)
    assert run.config == config
    run.start()
    run.advance(seconds=60)
    assert run.status is Status.FINISHED
    assert run.trainer.history == unbroken.trainer.history
    for a, b in zip(run.network.parameters, unbroken.network.parameters, strict=True):
        np.testing.assert_array_equal(a, b)


def test_diagnostics_and_playback_start_at_the_resumed_epoch() -> None:
    run = reopened(trained(SMALL, 5), interval=3)
    assert [s.epoch for s in run.monitor.history] == [5]
    assert not run.recording.started
    run.start()
    run.advance(seconds=60)
    assert [s.epoch for s in run.monitor.history] == [6, 9, 12]
    assert [f.epoch for f in run.recording.frames()] == list(range(5, 13))


@pytest.mark.parametrize("view", PAGES)
def test_page_renders_after_resuming(view: str) -> None:
    run = reopened(trained(SMALL, 5))
    assert not page(view, run).exception
    run.start()
    run.advance(seconds=0)
    run.pause()
    assert not page(view, run).exception
    assert not page(view, reopened(trained(SMALL, 12))).exception


def test_training_time_continues() -> None:
    run = trained(SMALL, 5)
    run.training_seconds = 12.5
    assert reopened(run).training_seconds == 12.5


def test_longest_run_fits_in_a_file() -> None:
    run = trained(replace(SMALL, epochs=5000), 1)
    metrics = {k: 0.1234567890123 for k in run.metrics}
    run.trainer.history.epochs[:] = [metrics] * 4999
    assert reopened(run).trainer.epoch == 4999


def test_own_data_is_needed_again_and_never_in_the_file() -> None:
    rng = np.random.default_rng(0)
    rows = [f"{a},{b},{a - b + 7654321}" for a, b in rng.random((40, 2))]
    table = read_csv("\n".join(["a,b,c", *rows]).encode(), "mine.csv")
    source = TableConfig(table, ("a", "b"), "c", predict_number=True)
    data = checkpoint_files.to_bytes(trained(SMALL.with_data(source), 3))
    assert b"76543" not in data
    assert checkpoint_files.from_bytes(data, MonitorConfig(), table).trainer.epoch == 3
    with pytest.raises(ValueError, match=r"your own file, mine\.csv"):
        checkpoint_files.from_bytes(data, MonitorConfig())


def test_checkpoint_from_python_is_explained(tmp_path: Path) -> None:
    path = tmp_path / "x.nscheckpoint"
    trained(SMALL, 2).trainer.save_checkpoint(path)
    assert read_metadata(path) == {}
    with pytest.raises(ValueError, match="not saved by Studio"):
        checkpoint_files.from_bytes(path.read_bytes(), MonitorConfig())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"seed": 7}, "data differs"),
        ({"name": "iris"}, "."),
        ({"name": "missing"}, "Unknown dataset"),
    ],
)
def test_changed_data_is_rejected(
    change: dict[str, object], message: str, tmp_path: Path
) -> None:
    run = trained(SMALL, 2)
    settings = json.loads(run.config.to_json())
    settings["data"] |= change
    path = tmp_path / "x.nscheckpoint"
    run.trainer.save_checkpoint(path, {"neuroscope_studio": settings})
    with pytest.raises(ValueError, match=message):
        checkpoint_files.from_bytes(path.read_bytes(), MonitorConfig())


def test_opening_a_checkpoint_on_the_dashboard() -> None:
    data = checkpoint_files.to_bytes(trained(SMALL, 5))
    app = page("dashboard", TrainingSession(SMALL, MonitorConfig()))
    app.file_uploader[0].upload("run.nscheckpoint", data).run()
    next(b for b in app.button if b.label == "Open file").click().run()
    assert not app.exception
    assert app.session_state["session"].trainer.epoch == 5
    app.file_uploader[0].upload("bad.nscheckpoint", data[:-9]).run()
    next(b for b in app.button if b.label == "Open file").click().run()
    assert "Could not open" in app.error[0].value
