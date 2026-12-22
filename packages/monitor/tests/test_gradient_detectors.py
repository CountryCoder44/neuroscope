from dataclasses import replace

import numpy as np
import pytest
from monitor_fakes import healthy, observation

from neuroscope.contracts import LayerObservation
from neuroscope.monitor import ExplodingGradientDetector, VanishingGradientDetector
from neuroscope.monitor.detectors import LayerContext
from neuroscope.monitor.detectors.gradients import typical_gradient
from neuroscope.monitor.statistics import LayerStatistics, compute_statistics


def layer(gradient: float, units: int = 4) -> LayerObservation:
    base = observation(healthy(units))  # Every weight is 1.
    return replace(
        base,
        weight_gradients=np.full((2, units), gradient),
        bias_gradients=np.full(units, gradient),
    )


def stats(gradient: float) -> LayerStatistics:
    return compute_statistics(layer(gradient))


def context(gradient: float, others: list[float], past: list[float]) -> LayerContext:
    own = stats(gradient)
    return LayerContext(
        layer(gradient),
        own,
        True,
        network=(own, *map(stats, others)),
        earlier=tuple(map(stats, past)),
    )


def test_typical_gradient_survives_huge_values() -> None:
    s = stats(1.0)
    huge = replace(s, parameter_gradient_norm=np.full(4, 1e200))
    assert typical_gradient(huge) == pytest.approx(1e200 / np.sqrt(3))


@pytest.mark.parametrize("units", [1, 4, 50])
def test_typical_gradient_does_not_depend_on_layer_size(units: int) -> None:
    assert typical_gradient(compute_statistics(layer(0.3, units))) == pytest.approx(0.3)


@pytest.mark.parametrize(
    ("gradient", "others", "found"),
    [
        (1e-6, [1e-2], True),
        (0.0, [1e-2], True),
        (1e-4, [1e-2], False),
        (1e-9, [1e-9, 2e-9], False),  # Converged: small everywhere.
        (0.0, [0.0], False),
        (1.0, [], False),
    ],
)
def test_vanishing_is_relative_to_other_layers(
    gradient: float, others: list[float], found: bool
) -> None:
    result = list(VanishingGradientDetector().detect(context(gradient, others, [])))
    assert bool(result) is found


@pytest.mark.parametrize(
    ("gradient", "past", "found"),
    [
        (1.0, [0.01] * 6, True),
        (0.05, [0.01] * 6, False),
        (1.0, [0.01] * 2, False),  # Too little history.
        (1e-5, [1e-2] + [1e-7] * 6, False),  # Noise after converging.
        (50.0, [], True),  # Far larger than the weights, even without history.
        (np.nan, [0.01] * 6, False),
    ],
)
def test_exploding_uses_history_and_weights(
    gradient: float, past: list[float], found: bool
) -> None:
    result = list(ExplodingGradientDetector().detect(context(gradient, [], past)))
    assert bool(result) is found


def test_nothing_is_reported_when_gradients_are_not_tracked() -> None:
    untracked = replace(layer(1), weight_gradients=None, bias_gradients=None)
    s = compute_statistics(untracked)
    c = LayerContext(untracked, s, True, network=(s, s), earlier=(s,) * 6)
    assert not list(VanishingGradientDetector().detect(c))
    assert not list(ExplodingGradientDetector().detect(c))
