import numpy as np
import pytest

from neuroscope.contracts import HealthState, Severity
from neuroscope.core import Dense, Network
from neuroscope.core.datasets import load_dataset
from neuroscope.monitor import Monitor
from neuroscope.monitor.ablation import AblationStudy


def test_monitor_does_not_change_training() -> None:
    data = load_dataset("two_moons", samples=80)

    def train(callbacks: list[Monitor]) -> list[np.ndarray]:
        model = Network(2, seed=1).add(Dense(6, "relu")).add(Dense(1, "sigmoid"))
        model.compile("adam")
        model.fit(data.X_train, data.y_train, epochs=5, callbacks=callbacks)
        return model.parameters

    for a, b in zip(train([]), train([Monitor()]), strict=True):
        np.testing.assert_array_equal(a, b)


def test_overflow_is_detected_and_stops_training() -> None:
    X = np.random.default_rng(0).normal(size=(64, 2))
    model = Network(2, seed=0).add(Dense(4, "relu")).add(Dense(1, "linear"))
    model.compile("sgd", "mse", learning_rate=1e6)
    monitor = Monitor()
    history = model.fit(X, X[:, 0], epochs=200, callbacks=[monitor])
    assert history.stop_reason and "Non-finite" in history.stop_reason
    assert monitor.report().active[0].severity is Severity.CRITICAL


@pytest.mark.parametrize("activation", ["tanh", "leaky_relu"])
def test_dead_detector_never_fires_for_activations_that_cannot_die(
    activation: str,
) -> None:
    data = load_dataset("two_moons", samples=200)
    model = Network(2, seed=0).add(Dense(8, activation, bias_init=-3))
    model.add(Dense(1, "sigmoid")).compile("adam")
    monitor = Monitor()
    model.fit(data.X_train, data.y_train, epochs=15, callbacks=[monitor])
    assert not [a for a in monitor.report().anomalies if a.detector == "dead_neuron"]


def test_ablating_a_dead_neuron_changes_nothing() -> None:
    data = load_dataset("two_moons", samples=200)
    model = Network(2, seed=0).add(Dense(8, "relu")).add(Dense(1, "sigmoid"))
    model.weights[0][:, 4], model.biases[0][4] = 0.0, -1.0
    model.compile()
    monitor = Monitor()
    model.fit(data.X_train, data.y_train, epochs=6, callbacks=[monitor])
    report = monitor.report()
    (ref,) = [r for r in report.flagged_neurons() if r == (0, 4)]
    assert report.health[ref].state is HealthState.FLAGGED
    study = AblationStudy(
        model, data.X_val, data.y_val, loss=model.loss.value, task="binary"
    )
    result = study.ablate(ref)
    assert result.loss_delta == 0
    assert result.mean_absolute_prediction_change == 0
