import numpy as np
import pytest

from neuroscope.studio.config import (
    PRESETS,
    DataConfig,
    LayerConfig,
    MonitorConfig,
    RunConfig,
)
from neuroscope.studio.session import Status, TrainingSession

SMALL = RunConfig(
    data=DataConfig(samples=60), hidden=(LayerConfig(4),), epochs=5, batch_size=16
)


@pytest.mark.parametrize("name", PRESETS)
def test_configuration_round_trips(name: str) -> None:
    config = PRESETS[name][1]
    assert RunConfig.from_json(config.to_json()) == config


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        "{}",
        SMALL.to_json().replace('"relu"', '"nope"'),
        SMALL.to_json().replace('"sgd"', '"nope"'),
        SMALL.to_json().replace('"units": 4', '"units": 0'),
        SMALL.to_json().replace('"units": 4', '"units": "4"'),
    ],
)
def test_invalid_configuration_is_a_value_error(text: str) -> None:
    with pytest.raises(ValueError):
        RunConfig.from_json(text)


def test_session_lifecycle() -> None:
    run = TrainingSession(SMALL, MonitorConfig())
    assert run.status is Status.READY
    run.advance()
    assert run.trainer.epoch == 0  # Nothing happens until it is started.
    run.start()
    run.advance(seconds=1e-9)
    assert (run.status, run.trainer.epoch) == (Status.RUNNING, 1)
    run.pause()
    run.advance()
    assert (run.status, run.trainer.epoch) == (Status.PAUSED, 1)
    run.start()
    run.advance(seconds=30)
    assert (run.status, run.trainer.epoch) == (Status.FINISHED, 5)
    run.start()
    assert run.status is Status.FINISHED


def test_stop_keeps_results() -> None:
    run = TrainingSession(SMALL, MonitorConfig())
    run.start()
    run.advance(seconds=1e-9)
    run.stop()
    assert run.status is Status.FINISHED
    assert run.trainer.history.stop_reason == "Stopped by request"
    assert "val_loss" in run.metrics


def test_pausing_does_not_change_the_result() -> None:
    straight, sliced = (TrainingSession(SMALL, MonitorConfig()) for _ in range(2))
    straight.start()
    straight.advance(seconds=30)
    while sliced.status is not Status.FINISHED:
        sliced.start()
        sliced.advance(seconds=1e-9)
        sliced.pause()
    for a, b in zip(
        straight.network.parameters, sliced.network.parameters, strict=True
    ):
        np.testing.assert_array_equal(a, b)
