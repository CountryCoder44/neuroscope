from dataclasses import replace

import numpy as np
import pytest

from neuroscope.contracts import EpochEnd, LayerInfo
from neuroscope.studio.charts.heatmap import activation_heatmap
from neuroscope.studio.charts.network import network_figure
from neuroscope.studio.config import DataConfig, LayerConfig, MonitorConfig, RunConfig
from neuroscope.studio.recording import Recording
from neuroscope.studio.replay import MAX_SAMPLES, Replay, heatmap_samples
from neuroscope.studio.session import TrainingSession

SMALL = RunConfig(
    data=DataConfig(samples=60), hidden=(LayerConfig(4),), epochs=12, batch_size=16
)


def trained(config: RunConfig = SMALL) -> TrainingSession:
    run = TrainingSession(config, MonitorConfig())
    run.start()
    run.advance(seconds=60)
    return run


def test_replayed_networks_reproduce_the_recorded_metrics_exactly() -> None:
    run = trained()
    replay = Replay(run)
    assert [f.epoch for f in replay.frames] == list(range(13))
    before = [p.copy() for p in run.network.parameters]
    for i, metrics in enumerate(run.trainer.history.epochs, 1):
        network = replay.network(i)
        assert (
            network.evaluate(run.data.X_train, run.data.y_train)["loss"]
            == (metrics["loss"])
        )
        assert (
            network.evaluate(run.data.X_val, run.data.y_val)["loss"]
            == (metrics["val_loss"])
        )
    assert run.trainer.epoch == 12  # Nothing was trained again.
    for a, b in zip(before, run.network.parameters, strict=True):
        np.testing.assert_array_equal(a, b)


def test_first_frame_is_the_untrained_network() -> None:
    first = Replay(trained()).network(0)
    for a, b in zip(first.parameters, SMALL.build().parameters, strict=True):
        np.testing.assert_array_equal(a, b)


def test_last_frame_has_the_current_health() -> None:
    run = trained()
    frame = Replay(run).frames[-1]
    assert frame.health == run.monitor.report().health


@pytest.mark.parametrize("epochs", [1, 4, 5, 6, 33, 100])
def test_long_recordings_stay_small_and_evenly_spaced(epochs: int) -> None:
    run = TrainingSession(SMALL, MonitorConfig())
    recording = Recording(run.network, run.monitor, max_frames=5)
    run.network.fit(
        run.data.X_train, run.data.y_train, epochs=epochs, callbacks=[recording]
    )
    found = [f.epoch for f in recording.frames()]
    assert (found[0], found[-1]) == (0, epochs)
    assert len(found) <= 6  # The limit, plus the latest epoch.
    steps = set(np.diff(found[:-1]))
    assert steps <= {recording.interval}
    assert found[-1] - found[-2] <= recording.interval


def test_memory_limit_lowers_the_number_of_frames() -> None:
    run = TrainingSession(SMALL, MonitorConfig())
    size = sum(p.nbytes for p in run.network.parameters)
    recording = Recording(run.network, run.monitor, max_bytes=3 * size)
    run.network.fit(
        run.data.X_train, run.data.y_train, epochs=20, callbacks=[recording]
    )
    assert len(recording.frames()) <= 4


def test_replay_notices_new_epochs() -> None:
    run = TrainingSession(SMALL, MonitorConfig())
    run.start()
    run.advance(seconds=1e-9)
    replay = Replay(run)
    assert replay.is_current(run)
    run.advance(seconds=1e-9)
    assert not replay.is_current(run)


def test_scales_are_the_same_at_every_epoch() -> None:
    replay = Replay(trained(replace(SMALL, hidden=(LayerConfig(30, "tanh"),))))
    X = replay.run.data.X_val
    for mode in ("Activation", "Weight"):
        tops, drawn = set(), set()
        for i, frame in enumerate(replay.frames):
            figure = network_figure(
                replay.network(i).inspect(X), frame.health, mode, view=replay.view
            )
            nodes = next(t for t in figure.data if t.customdata is not None)
            tops.add(nodes.marker.cmax)
            drawn.add(tuple(map(tuple, nodes.customdata)))
            assert max(nodes.marker.color) <= nodes.marker.cmax
        assert len(tops) == len(drawn) == 1
    assert replay.lows[0] < 0 < replay.highs[0]


def test_a_failed_run_can_be_replayed() -> None:
    run = trained(replace(SMALL, loss="mse", hidden=(LayerConfig(4),)))
    assert run.recording.epoch
    for p in run.network.parameters:
        p[...] = np.nan
    run.recording.on_epoch_end(
        EpochEnd(run.network, run.recording.epoch + 1, {}, 0.1, lambda: None)
    )
    replay = Replay(run)
    observation = replay.network(-1).inspect(run.data.X_val)
    network_figure(observation, {}, "Weight", view=replay.view)
    layer = observation.layers[0]
    activation_heatmap(
        layer.activations, run.data.y_val[:, 0], layer.info, run.data.class_names
    )


def test_heatmap_samples_are_sorted_and_limited() -> None:
    run = TrainingSession(
        replace(SMALL, data=DataConfig(samples=2000)), MonitorConfig()
    )
    samples, labels = heatmap_samples(run)
    assert samples.shape == (MAX_SAMPLES, 2)
    assert list(labels) == sorted(labels)
    assert set(labels) == {0, 1}


@pytest.mark.parametrize(("low", "zmin"), [(0.0, 0.0), (-3.0, -3.0)])
def test_heatmap_centers_signed_values_on_zero(low: float, zmin: float) -> None:
    values = np.array([[low, 1.0], [0.5, 2.0], [1.0, 3.0]])
    info = LayerInfo(0, "hidden_1", 2, 2, "relu")
    heatmap = activation_heatmap(
        values, np.array([0.0, 0.0, 1.0]), info, ("0", "1")
    ).data[0]
    assert (heatmap.zmin, heatmap.zmax) == (zmin, 3.0)
    np.testing.assert_array_equal(heatmap.z, values.T)
