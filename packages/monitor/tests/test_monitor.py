import csv
import json
from pathlib import Path

import numpy as np
import pytest
from monitor_fakes import ScriptedModel, begin, healthy, observation, run_epoch

from neuroscope.contracts import BatchEnd, HealthState, NeuronRef, Severity
from neuroscope.monitor import Monitor
from neuroscope.monitor.detectors import Finding, LayerContext

DEAD = NeuronRef(0, 3)


def layers() -> tuple[ScriptedModel, ScriptedModel]:
    """A healthy model, and one whose neuron 3 is dead."""
    a = healthy()
    a[:, 3] = 0
    return ScriptedModel(observation(healthy())), ScriptedModel(observation(a))


def state(monitor: Monitor) -> HealthState:
    return monitor.report().health[DEAD].state


def test_dead_neuron_lifecycle() -> None:
    good, bad = layers()
    monitor = Monitor()
    begin(monitor, bad)
    assert state(monitor) is HealthState.INSUFFICIENT_DATA
    for epoch in range(1, 5):
        run_epoch(monitor, bad, epoch)
        assert state(monitor) is HealthState.MONITORING
    run_epoch(monitor, bad, 5)
    (anomaly,) = monitor.report().active
    assert (anomaly.first_epoch, anomaly.duration) == (1, 5)
    assert monitor.report().flagged_neurons() == (DEAD,)

    run_epoch(monitor, good, 6)
    assert state(monitor) is HealthState.FLAGGED  # One clean epoch is not enough.
    run_epoch(monitor, good, 7)
    assert state(monitor) is HealthState.RECOVERED
    assert monitor.report().anomalies[0].recovered_epoch == 7

    for epoch in range(8, 13):
        run_epoch(monitor, bad, epoch)
    first, second = monitor.report().anomalies
    assert first.id != second.id
    assert second.first_epoch == 8


def test_brief_silence_is_not_flagged() -> None:
    good, bad = layers()
    monitor = Monitor()
    begin(monitor, bad)
    for epoch in range(1, 20):
        run_epoch(monitor, good if epoch % 5 == 0 else bad, epoch)
    assert not monitor.report().anomalies


def test_healthy_network() -> None:
    good, _ = layers()
    monitor = Monitor()
    begin(monitor, good)
    for epoch in range(1, 11):
        run_epoch(monitor, good, epoch)
    report = monitor.report()
    assert not report.anomalies
    assert {h.state for h in report.health.values()} == {HealthState.HEALTHY}


def test_small_sample_is_never_called_healthy_or_dead() -> None:
    _, bad = layers()
    monitor = Monitor()
    begin(monitor, bad, samples=10)
    for epoch in range(1, 11):
        run_epoch(monitor, bad, epoch)
    assert not monitor.report().anomalies
    assert state(monitor) is HealthState.INSUFFICIENT_DATA


def test_every_epoch_uses_the_same_samples() -> None:
    good, _ = layers()
    monitor = Monitor(sample_size=30)
    begin(monitor, good)
    for epoch in range(1, 4):
        run_epoch(monitor, good, epoch)
    first, *rest = good.inputs_seen
    assert first.shape == (30, 2)
    assert all(np.array_equal(first, X) for X in rest)


def test_batch_failure_is_reported_at_once_and_stays_active() -> None:
    good, _ = layers()
    monitor = Monitor(interval=10)
    begin(monitor, good)
    monitor.on_batch_end(BatchEnd(good, 1, 7, float("nan"), False))
    (anomaly,) = monitor.report().active
    assert (anomaly.batch, anomaly.layer) == (7, None)
    run_epoch(monitor, good, 1)
    (anomaly,) = monitor.report().active
    assert (anomaly.batch, anomaly.duration) == (7, 1)


def test_interval_retention_and_reset() -> None:
    good, _ = layers()
    monitor = Monitor(interval=2, history_limit=3)
    begin(monitor, good)
    for epoch in range(1, 13):
        run_epoch(monitor, good, epoch)
    assert [s.epoch for s in monitor.history] == [8, 10, 12]
    begin(monitor, good)
    assert not monitor.history


def test_tracking_and_detection_can_be_disabled() -> None:
    _, bad = layers()
    monitor = Monitor(track_activations=False, detect_anomalies=False)
    begin(monitor, bad)
    for epoch in range(1, 8):
        run_epoch(monitor, bad, epoch)
    stats = monitor.history[-1].layers[0]
    assert np.isnan(stats.activation_mean).all()
    assert np.isfinite(stats.incoming_weight_norm).all()
    assert state(monitor) is HealthState.INSUFFICIENT_DATA


def test_export(tmp_path: Path) -> None:
    _, bad = layers()
    monitor = Monitor()
    begin(monitor, bad)
    for epoch in range(1, 7):
        run_epoch(monitor, bad, epoch)
    monitor.export(tmp_path / "d.json")
    monitor.export(tmp_path / "d.csv")
    document = json.loads((tmp_path / "d.json").read_text("utf-8"))
    assert len(document["neurons"]) == 6 * 8
    assert document["neurons"][0]["saturation_fraction"] is None
    assert document["anomalies"][0]["severity"] == "WARNING"
    with (tmp_path / "d.csv").open(encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 6 * 8
    with pytest.raises(ValueError, match="json"):
        monitor.export(tmp_path / "d.txt")


def test_summary_describes_the_problem() -> None:
    _, bad = layers()
    monitor = Monitor()
    assert monitor.report().summary() == "No diagnostic data has been collected."
    begin(monitor, bad)
    for epoch in range(1, 6):
        run_epoch(monitor, bad, epoch)
    summary = monitor.report().summary()
    assert "7 healthy, 1 flagged" in summary
    assert "Layer 0, neuron 3: dead_neuron since epoch 1" in summary


def test_informational_findings_do_not_flag_a_neuron() -> None:
    a = healthy()
    a[:, 3] = 2 * a[:, 5]
    model = ScriptedModel(observation(a))
    monitor = Monitor()
    begin(monitor, model)
    for epoch in range(1, 7):
        run_epoch(monitor, model, epoch)
        assert state(monitor) is not HealthState.MONITORING
    report = monitor.report()
    assert [x.detector for x in report.active] == ["redundant_neuron"] * 2
    assert not report.flagged_neurons()
    assert report.health[DEAD].state is HealthState.HEALTHY
    assert report.health[DEAD].severity is Severity.INFORMATIONAL
    assert "2 notes" in report.summary()


def test_detectors_receive_recent_history() -> None:
    seen: list[int] = []

    class Spy:
        name, patience = "spy", 1

        def detect(self, layer: LayerContext) -> list[Finding]:
            seen.append(len(layer.earlier))
            assert layer.network == (layer.statistics,)
            return []

    good, _ = layers()
    monitor = Monitor(detectors=[Spy()])
    begin(monitor, good)
    for epoch in range(1, 24):
        run_epoch(monitor, good, epoch)
    assert seen == [*range(20), 20, 20, 20]


def test_examine_gives_statistics_without_flagging() -> None:
    _, bad = layers()
    monitor = Monitor(interval=5)
    X = np.zeros((200, 2))
    monitor.examine(bad, X, X[:, :1])
    assert monitor.history[-1].layers[0].zero_fraction[3] == 1
    assert state(monitor) is HealthState.MONITORING
    assert not monitor.report().anomalies
