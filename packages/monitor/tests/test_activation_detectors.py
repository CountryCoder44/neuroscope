import numpy as np
import pytest
from monitor_fakes import healthy, observation

from neuroscope.contracts import FloatArray, LayerInfo, LayerObservation, Severity
from neuroscope.monitor import (
    InactiveNeuronDetector,
    RedundantNeuronDetector,
    SaturatedNeuronDetector,
)
from neuroscope.monitor.detectors import LayerContext
from neuroscope.monitor.statistics import compute_statistics


def context(layer: LayerObservation, enough: bool = True) -> LayerContext:
    return LayerContext(layer, compute_statistics(layer), enough)


def signals(units: int = 4, samples: int = 200) -> FloatArray:
    return np.random.default_rng(3).uniform(0.2, 0.8, (samples, units))


def test_stuck_and_switching_saturation_differ_in_severity() -> None:
    a = signals()
    a[:, 0] = 0.999
    a[:, 1] = np.where(np.arange(200) % 2, 0.999, 0.001)
    stuck, switching = SaturatedNeuronDetector().detect(
        context(observation(a, "sigmoid"))
    )
    assert (stuck.neuron, stuck.severity) == (0, Severity.WARNING)
    assert (switching.neuron, switching.severity) == (1, Severity.REVIEW)


def test_confident_output_and_other_activations_are_not_saturated() -> None:
    a = np.full((50, 1), 0.999)
    layer = observation(a, "sigmoid")
    info = LayerInfo(0, "output", 2, 1, "sigmoid", is_output=True)
    output = LayerObservation(info, a, layer.weights, layer.biases)
    detector = SaturatedNeuronDetector()
    assert not list(detector.detect(context(output)))
    assert not list(detector.detect(context(observation(a, "relu"))))
    assert not list(detector.detect(context(layer, enough=False)))


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_inactivity_does_not_depend_on_scale(scale: float) -> None:
    a = signals()
    a[:, 2] = 5 + 1e-3 * a[:, 2]
    (finding,) = InactiveNeuronDetector().detect(
        context(observation(a * scale, "linear"))
    )
    assert finding.neuron == 2


def test_dead_relu_is_not_also_reported_as_inactive_or_redundant() -> None:
    a = healthy()
    a[:, [2, 3]] = 0
    for detector in (InactiveNeuronDetector(), RedundantNeuronDetector()):
        assert not list(detector.detect(context(observation(a))))


@pytest.mark.parametrize("scale", [1.0, 1e200])
def test_redundant_neurons_name_each_other(scale: float) -> None:
    a = signals()
    a[:, 3] = 7 - 2 * a[:, 1]  # A reversed copy: correlation -1.
    a *= scale
    first, second = RedundantNeuronDetector().detect(context(observation(a, "linear")))
    assert (first.neuron, first.evidence["closest_neuron"]) == (1, 3)
    assert (second.neuron, second.evidence["closest_neuron"]) == (3, 1)
    assert first.evidence["correlation"] == pytest.approx(-1)


def test_constant_neurons_are_excluded_from_correlation() -> None:
    a = signals()
    a[:, [0, 1]] = 0.5
    assert not list(RedundantNeuronDetector().detect(context(observation(a, "tanh"))))
    a[:, [0, 1, 2]] = 0.5  # Fewer than two usable neurons.
    assert not list(RedundantNeuronDetector().detect(context(observation(a, "tanh"))))
