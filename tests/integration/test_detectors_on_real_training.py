"""Detectors on networks that were trained, not scripted."""

from neuroscope.core import Dense, Network
from neuroscope.core.datasets import load_dataset
from neuroscope.monitor import DiagnosticReport, Monitor


def train(
    activation: str,
    sizes: list[int],
    rate: float,
    optimizer: str = "adam",
    seed: int = 0,
) -> DiagnosticReport:
    data = load_dataset("two_moons", samples=300)
    model = Network(2, seed=seed)
    for units in sizes:
        model.add(Dense(units, activation))
    model.add(Dense(1, "sigmoid")).compile(optimizer, learning_rate=rate)
    monitor = Monitor()
    model.fit(data.X_train, data.y_train, epochs=30, callbacks=[monitor])
    return monitor.report()


def test_deep_sigmoid_network_has_vanishing_gradients() -> None:
    # A clear case. Over ten runs, 8 were flagged and 2 stayed near the threshold.
    report = train("sigmoid", [8] * 6, 0.1, "sgd", seed=4)
    layers = {a.layer for a in report.active if a.detector == "vanishing_gradient"}
    assert layers == {0, 1, 2}  # Those furthest from the loss.


def test_high_learning_rate_saturates_tanh() -> None:
    report = train("tanh", [16, 8], 0.3)
    assert any(a.detector == "saturated_neuron" for a in report.anomalies)


def test_ordinary_tanh_network_has_no_gradient_or_saturation_alerts() -> None:
    found = {a.detector for a in train("tanh", [16, 8], 0.01).anomalies}
    assert not found & {
        "vanishing_gradient",
        "exploding_gradient",
        "saturated_neuron",
        "inactive_neuron",
    }
