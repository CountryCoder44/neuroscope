from dataclasses import replace

import numpy as np
import pytest
from monitor_fakes import healthy, observation

from neuroscope.contracts import FloatArray, LayerObservation
from neuroscope.monitor import DominantNeuronDetector, UnstableNeuronDetector
from neuroscope.monitor.detectors import LayerContext
from neuroscope.monitor.statistics import LayerStatistics, compute_statistics


def context(
    layer: LayerObservation,
    earlier: tuple[LayerStatistics, ...] = (),
    statistics: LayerStatistics | None = None,
    enough: bool = True,
) -> LayerContext:
    stats = statistics or compute_statistics(layer)
    return LayerContext(layer, stats, enough, earlier=earlier)


def dominated(units: int, first: float) -> LayerObservation:
    """Every neuron outputs 1; outgoing weights are 1 except the first."""
    outgoing = np.ones((units, 2))
    outgoing[0] = -first
    return observation(np.ones((50, units)), "linear", outgoing=outgoing)


def test_dominance_is_a_share_of_the_layers_output() -> None:
    # Contributions are 12 and 2 + 2 + 2, so the share is 12 / 18.
    (finding,) = DominantNeuronDetector().detect(context(dominated(4, 6)))
    assert finding.neuron == 0
    assert finding.observed == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "layer",
    [
        dominated(4, 2.9),  # Just under half.
        dominated(3, 100),  # Too few neurons.
        observation(np.ones((50, 4)), "linear"),  # Output layer.
        observation(np.zeros((50, 4)), outgoing=np.ones((4, 2))),
    ],
)
def test_no_dominance(layer: LayerObservation) -> None:
    assert not list(DominantNeuronDetector().detect(context(layer)))


def test_dominance_survives_huge_values() -> None:
    layer = dominated(4, 6)
    huge = replace(
        layer,
        activations=layer.activations * 1e200,
        outgoing_weights=np.ones((4, 2)) * 1e200,
    )
    assert not list(DominantNeuronDetector().detect(context(huge)))


LAYER = observation(healthy(4), "linear")
BASE = replace(
    compute_statistics(LAYER),
    weight_change=np.zeros(4),
    activation_mean=np.zeros(4),
    activation_std=np.ones(4),
)


def series(name: str, values: list[float]) -> LayerContext:
    """Give neuron 1 these values of one statistic over time."""

    def at(value: float) -> LayerStatistics:
        changed: FloatArray = getattr(BASE, name).copy()
        changed[1] = value
        return replace(BASE, **{name: changed})

    *earlier, now = map(at, values)
    return context(LAYER, tuple(earlier), now)


UNSTABLE = {
    "activation_mean": [0.0, 1.0] * 5,
    "weight_change": [1.0] * 10,
    "parameter_gradient_norm": [1.0, 100.0] * 5,
}


@pytest.mark.parametrize("name", UNSTABLE)
def test_each_kind_of_instability_is_found(name: str) -> None:
    (finding,) = UnstableNeuronDetector().detect(series(name, UNSTABLE[name]))
    assert finding.neuron == 1
    kind = {"weight_change": "weights", "activation_mean": "activation"}
    assert kind.get(name, "gradient") in finding.expected


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("activation_mean", [0.0] * 5 + [9.0] * 5),  # One jump.
        ("activation_mean", [0.1 * i for i in range(10)]),  # Steady learning.
        ("weight_change", [1.0] * 9),  # Too little history.
        ("parameter_gradient_norm", [0.0, 1.0] * 5),  # Undefined ratio.
        ("parameter_gradient_norm", [np.nan] * 10),  # Not tracked.
    ],
)
def test_ordinary_change_is_not_instability(name: str, values: list[float]) -> None:
    assert not list(UnstableNeuronDetector().detect(series(name, values)))


def test_small_samples_do_not_judge_activations() -> None:
    c = series("activation_mean", UNSTABLE["activation_mean"])
    assert not list(UnstableNeuronDetector().detect(replace(c, enough_samples=False)))
