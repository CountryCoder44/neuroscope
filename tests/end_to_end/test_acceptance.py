"""The measurable Version 0.1 acceptance criteria, using Studio's examples."""

import numpy as np
import pytest

from neuroscope.contracts import HealthState
from neuroscope.studio.config import PRESETS, MonitorConfig
from neuroscope.studio.session import TrainingSession


@pytest.fixture(scope="module")
def runs() -> dict[str, TrainingSession]:
    results = {}
    for name, (_, config) in PRESETS.items():
        run = TrainingSession(config, MonitorConfig())
        run.start()
        run.advance(seconds=60)
        assert run.trainer.finished
        results[name] = run
    return results


def test_xor_is_solved(runs: dict[str, TrainingSession]) -> None:
    run = runs["XOR"]
    predicted = run.network.predict([[0, 0], [0, 1], [1, 0], [1, 1]]) >= 0.5
    np.testing.assert_array_equal(predicted[:, 0], [False, True, True, False])


def test_two_moons_is_accurate_and_healthy(runs: dict[str, TrainingSession]) -> None:
    run = runs["Healthy Two Moons"]
    assert run.metrics["val_accuracy"] >= 0.9
    report = run.monitor.report()
    assert not report.flagged_neurons()
    # One neuron is briefly near-silent early in training and then recovers.
    states = [h.state for h in report.health.values()]
    assert states.count(HealthState.HEALTHY) == 24
    assert states.count(HealthState.RECOVERED) == 1


def test_dead_neurons_are_flagged_and_explained(
    runs: dict[str, TrainingSession],
) -> None:
    run = runs["Dead neurons"]
    dead = [a for a in run.monitor.report().active if a.detector == "dead_neuron"]
    assert dead
    hidden = run.network.inspect(run.data.X_train).layers
    for anomaly in dead:
        assert anomaly.layer is not None
        assert anomaly.explanation and anomaly.suggested_actions
        # Check the claim against the network, not against Monitor's own numbers.
        outputs = hidden[anomaly.layer].activations[:, anomaly.neuron]
        assert np.mean(outputs == 0) >= 0.98
