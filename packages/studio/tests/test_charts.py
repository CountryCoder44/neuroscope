import numpy as np
import pytest

from neuroscope.contracts import (
    Anomaly,
    HealthState,
    NetworkObservation,
    NeuronRef,
    Severity,
)
from neuroscope.core import Dense, Network
from neuroscope.monitor import NeuronHealth
from neuroscope.studio import theme
from neuroscope.studio.charts.layout import visible_neurons
from neuroscope.studio.charts.network import MODES, network_figure
from neuroscope.studio.charts.neuron import anomaly_timeline


def observe(units: int) -> NetworkObservation:
    model = Network(2, seed=0).add(Dense(units, "relu")).add(Dense(1, "sigmoid"))
    model.compile()
    return model.inspect(np.ones((3, 2)), np.ones(3))


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_draws_every_neuron(mode: str) -> None:
    ref = NeuronRef(0, 2)
    figure = network_figure(observe(5), {}, mode, ref, [ref])
    drawn = {
        tuple(d) for t in figure.data if t.customdata is not None for d in t.customdata
    }
    assert drawn == {(0, j) for j in range(5)} | {(1, 0)}


def test_health_is_shown_by_shape_and_label_as_well_as_color() -> None:
    health = {
        NeuronRef(0, 0): NeuronHealth(HealthState.HEALTHY),
        NeuronRef(0, 1): NeuronHealth(HealthState.FLAGGED, Severity.WARNING),
    }
    traces = {t.name: t for t in network_figure(observe(2), health).data}
    healthy, warning = traces["Healthy"].marker, traces["Warning"].marker
    assert healthy.color != warning.color
    assert healthy.symbol != warning.symbol


def test_large_layers_keep_selected_and_flagged_neurons() -> None:
    layer = observe(100).layers[0]
    flagged, selected = NeuronRef(0, 97), NeuronRef(0, 98)
    health = {flagged: NeuronHealth(HealthState.FLAGGED, Severity.REVIEW)}
    shown = visible_neurons(layer, health, selected)
    assert len(shown) == 16
    assert {97, 98} <= set(shown)


def test_non_finite_weights_can_be_drawn() -> None:
    observation = observe(3)
    observation.layers[0].weights[:] = np.nan
    network_figure(observation, {}, "Weight")


def test_timeline_counts_conditions_until_they_recover() -> None:
    def event(first: int, recovered: int | None) -> Anomaly:
        return Anomaly(
            id="id",
            detector="d",
            severity=Severity.REVIEW,
            layer=0,
            neuron=0,
            first_epoch=first,
            epoch=9,
            duration=1,
            observed=1.0,
            expected="",
            threshold=1.0,
            explanation="",
            recovered_epoch=recovered,
        )

    figure = anomaly_timeline([event(1, 3), event(2, None)], [1, 2, 3, 4])
    assert list(figure.data[0].y) == [1, 2, 1, 1]


def test_every_severity_and_state_has_a_style() -> None:
    assert all(theme.severity_style(s).label for s in Severity)
    assert all(
        theme.health_style(NeuronHealth(s)).label
        for s in HealthState
        if s is not HealthState.FLAGGED
    )
