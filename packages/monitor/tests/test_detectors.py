import numpy as np
import pytest
from monitor_fakes import healthy, observation

from neuroscope.contracts import BatchEnd, LayerObservation, Severity
from neuroscope.monitor import (
    DeadNeuronDetector,
    NumericalFailureDetector,
    WeightOutlierDetector,
    default_detectors,
)
from neuroscope.monitor.detectors import LayerContext
from neuroscope.monitor.detectors.weight_outlier import modified_z_scores
from neuroscope.monitor.statistics import compute_statistics


def context(layer: LayerObservation, enough: bool = True) -> LayerContext:
    return LayerContext(layer, compute_statistics(layer), enough)


@pytest.mark.parametrize("detector", default_detectors(), ids=lambda d: d.name)
@pytest.mark.parametrize("activation", ["relu", "sigmoid", "tanh", "linear"])
def test_healthy_layer_has_no_findings(detector, activation) -> None:  # type: ignore[no-untyped-def]
    weights = np.random.default_rng(1).normal(size=(4, 8))
    layer = observation(healthy(), activation, weights, weights.T)
    assert not list(detector.detect(context(layer)))


def test_dead_relu_is_found() -> None:
    a = healthy()
    a[:, 3] = 0
    (finding,) = DeadNeuronDetector().detect(context(observation(a)))
    assert (finding.neuron, finding.severity) == (3, Severity.WARNING)
    assert finding.observed == 1.0


def test_rarely_active_relu_is_only_a_review() -> None:
    a = healthy()
    a[:, 3] = 0
    a[0, 3] = 5  # Active on 1 of 200 samples: 99.5% zero.
    (finding,) = DeadNeuronDetector().detect(context(observation(a)))
    assert finding.severity is Severity.REVIEW
    assert "specialized" in finding.explanation


def test_dead_detector_ignores_other_activations_and_small_samples() -> None:
    zeros = np.zeros((50, 2))
    detector = DeadNeuronDetector()
    assert not list(detector.detect(context(observation(zeros, "leaky_relu"))))
    assert not list(detector.detect(context(observation(zeros), enough=False)))


def test_modified_z_scores() -> None:
    # Median 3, deviations 2 1 0 1 97, MAD 1.
    scores = modified_z_scores(np.array([1.0, 2, 3, 4, 100]))
    np.testing.assert_allclose(scores, 0.6745 * np.array([-2, -1, 0, 1, 97]))
    np.testing.assert_array_equal(modified_z_scores(np.full(5, 7.0)), np.zeros(5))
    # MAD is zero here, so the mean absolute deviation is used.
    scores = modified_z_scores(np.array([1.0] * 7 + [9.0]))
    assert scores[-1] == pytest.approx(8 / 1.253314)


@pytest.mark.parametrize("direction", ["incoming", "outgoing"])
def test_weight_outlier_is_found_in_each_direction(direction: str) -> None:
    normal = np.random.default_rng(0).normal(size=(4, 8))
    extreme = normal.copy()
    extreme[:, 2] *= 50
    incoming, outgoing = (
        (extreme, normal.T) if direction == "incoming" else (normal, extreme.T)
    )
    layer = observation(healthy(), weights=incoming, outgoing=outgoing)
    (finding,) = WeightOutlierDetector().detect(context(layer))
    assert finding.neuron == 2
    assert f"{direction} weight norm" in finding.explanation


def test_weight_outlier_needs_enough_peers_and_a_real_difference() -> None:
    few = np.ones((2, 5))
    few[:, 0] = 100
    layer = observation(healthy(5), weights=few)
    assert not list(WeightOutlierDetector().detect(context(layer)))
    uniform = np.ones((2, 8))
    uniform[:, 0] = 1.01  # Scores 6.4, but is only 1% larger.
    layer = observation(healthy(), weights=uniform)
    assert not list(WeightOutlierDetector().detect(context(layer)))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("where", ["activations", "weights"])
def test_non_finite_values_are_critical(value: float, where: str) -> None:
    layer = observation(healthy())
    getattr(layer, where)[0, 5] = value
    (finding,) = NumericalFailureDetector().detect(context(layer))
    assert (finding.neuron, finding.severity) == (5, Severity.CRITICAL)
    assert where in finding.explanation
    assert finding.evidence["nan_values"] == np.isnan(value)


def test_batch_failure() -> None:
    model = None  # The detector does not use it.
    check = NumericalFailureDetector().check_batch
    assert check(BatchEnd(model, 1, 1, 0.5, True)) is None  # type: ignore[arg-type]
    assert check(BatchEnd(model, 1, 1, 0.5, False))  # type: ignore[arg-type]
    assert check(BatchEnd(model, 1, 1, np.nan, True))  # type: ignore[arg-type]
