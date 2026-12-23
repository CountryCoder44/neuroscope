"""The training callback that collects statistics and runs detectors."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from neuroscope.contracts import (
    BatchEnd,
    Callback,
    EpochEnd,
    FloatArray,
    HealthState,
    InspectableModel,
    LayerInfo,
    NetworkObservation,
    NeuronRef,
    Severity,
    TrainBegin,
)
from neuroscope.monitor.detectors import (
    Detector,
    Finding,
    LayerContext,
    NumericalFailureDetector,
    default_detectors,
)
from neuroscope.monitor.export import export
from neuroscope.monitor.report import DiagnosticReport, NeuronHealth
from neuroscope.monitor.statistics import NetworkSnapshot, compute_statistics
from neuroscope.monitor.tracker import AnomalyTracker

#: How many earlier snapshots detectors can compare with.
RECENT_EPOCHS = 20


class Monitor(Callback):
    """Observes a network as it trains. Never modifies it.

    Every diagnostic epoch uses the same randomly chosen training samples, so
    changes in the statistics come from the network and not from the data.
    Raw activations are discarded once summarized.

    Args:
        track_activations: Collect activation statistics.
        track_gradients: Collect gradient statistics.
        track_weights: Collect weight and bias statistics.
        detect_anomalies: Run the detectors.
        detectors: Detectors to run. Defaults to all, with default settings.
        interval: Collect diagnostics every this many epochs. Patience and
            recovery count diagnostic epochs, not training epochs.
        sample_size: Maximum number of training samples in the diagnostic sample.
        min_samples: Below this many samples, activations are not judged.
        history_limit: Snapshots to keep; the oldest are dropped first.
        seed: Seeds the choice of diagnostic samples.
    """

    def __init__(
        self,
        track_activations: bool = True,
        track_gradients: bool = True,
        track_weights: bool = True,
        detect_anomalies: bool = True,
        *,
        detectors: Sequence[Detector] | None = None,
        interval: int = 1,
        sample_size: int = 256,
        min_samples: int = 20,
        history_limit: int = 500,
        seed: int = 0,
    ) -> None:
        """Validate and store the configuration."""
        if min(interval, sample_size, min_samples, history_limit) < 1:
            raise ValueError(
                "interval, sample_size, min_samples, and history_limit must be "
                "at least 1."
            )
        self.track_activations = track_activations
        self.track_gradients = track_gradients
        self.track_weights = track_weights
        chosen = default_detectors() if detectors is None else tuple(detectors)
        self.detectors = chosen if detect_anomalies else ()
        self.interval = interval
        self.sample_size = sample_size
        self.min_samples = min_samples
        self.seed = seed
        self.history: deque[NetworkSnapshot] = deque(maxlen=history_limit)
        self._reset()

    def _reset(self) -> None:
        self.history.clear()
        self._tracker = AnomalyTracker({d.name: d.patience for d in self.detectors})
        self._layers: tuple[LayerInfo, ...] = ()
        self._sample: tuple[FloatArray, FloatArray] | None = None
        self._previous: NetworkObservation | None = None
        self._batch_failure: Finding | None = None
        self._diagnosed = 0

    def examine(
        self, model: InspectableModel, X: FloatArray, y: FloatArray, epoch: int = 0
    ) -> None:
        """Take one snapshot of a model that is not being trained.

        Replaces any earlier history. One snapshot gives full statistics, but
        conditions that must last several epochs are not flagged. ``epoch`` is
        how long the model has been trained, if known.
        """
        self.on_train_begin(TrainBegin(model, X, y, epochs=0, batch_size=len(X)))
        self._diagnose(EpochEnd(model, epoch, {}, float("nan"), lambda: None))

    def on_train_begin(self, event: TrainBegin) -> None:
        """Forget earlier runs and choose the diagnostic sample."""
        self._reset()
        self._layers = event.model.layer_info()
        size = min(self.sample_size, len(event.X))
        rng = np.random.default_rng(self.seed)
        rows = np.sort(rng.choice(len(event.X), size, replace=False))
        self._sample = event.X[rows], event.y[rows]
        # Kept so the first snapshot can report changes since initialization.
        self._previous = event.model.inspect(self._sample[0])

    def on_batch_end(self, event: BatchEnd) -> None:
        """Report numerical failures as soon as they happen."""
        for detector in self.detectors:
            if isinstance(detector, NumericalFailureDetector):
                finding = detector.check_batch(event)
                if finding:
                    self._batch_failure = finding
                    self._tracker.raise_now(event.epoch, event.batch, finding)

    def on_epoch_end(self, event: EpochEnd) -> None:
        """Summarize the network and update anomalies."""
        if self._sample is None:
            raise RuntimeError("Monitor received an epoch before training began.")
        if event.epoch % self.interval and self._batch_failure is None:
            return
        self._diagnose(event)

    def _diagnose(self, event: EpochEnd) -> None:
        assert self._sample is not None
        X, y = self._sample
        observation = event.model.inspect(X, y if self.track_gradients else None)
        previous = self._previous.layers if self._previous else observation.layers
        statistics = tuple(
            compute_statistics(
                layer,
                before,
                activations=self.track_activations,
                weights=self.track_weights,
            )
            for layer, before in zip(observation.layers, previous, strict=True)
        )
        recent = list(self.history)[-RECENT_EPOCHS:]
        self.history.append(
            NetworkSnapshot(event.epoch, statistics, dict(event.metrics))
        )
        findings = [
            finding
            for i, layer in enumerate(observation.layers)
            for detector in self.detectors
            for finding in detector.detect(
                LayerContext(
                    observation=layer,
                    statistics=statistics[i],
                    enough_samples=len(X) >= self.min_samples,
                    network=statistics,
                    earlier=tuple(s.layers[i] for s in recent),
                )
            )
        ]
        if self._batch_failure:
            # Include it so that it is not treated as already recovered.
            self._tracker.update(event.epoch, [*findings, self._batch_failure])
            self._batch_failure = None
        else:
            self._tracker.update(event.epoch, findings)
        self._previous = observation
        self._diagnosed += 1

    def report(self) -> DiagnosticReport:
        """Return the current conclusions."""
        return DiagnosticReport(
            epoch=self.history[-1].epoch if self.history else 0,
            health=self._health(),
            anomalies=tuple(self._tracker.events),
        )

    def export(self, path: str | Path) -> None:
        """Write the collected history to a ``.json`` or ``.csv`` file."""
        export(path, self.history, self._tracker.events)

    def _health(self) -> dict[NeuronRef, NeuronHealth]:
        events = self._tracker.events
        pending = {(k.layer, k.neuron) for k in self._tracker.pending}
        recovered = {
            (a.layer, a.neuron)
            for a in events
            if not a.active and a.severity > Severity.INFORMATIONAL
        }
        # A neuron is not called healthy until every detector's patience has passed.
        settled = self._diagnosed >= max(
            (d.patience for d in self.detectors), default=1
        )
        enough = (
            bool(self.detectors)
            and settled
            and self._sample is not None
            and len(self._sample[0]) >= self.min_samples
        )
        health = {}
        for info in self._layers:
            for j in range(info.units):
                ref = NeuronRef(info.index, j)
                active = [
                    a.severity
                    for a in events
                    if a.active and ref == (a.layer, a.neuron)
                ]
                worst = max(active, default=None)
                if worst is not None and worst > Severity.INFORMATIONAL:
                    health[ref] = NeuronHealth(HealthState.FLAGGED, worst)
                elif ref in pending:
                    health[ref] = NeuronHealth(HealthState.MONITORING)
                elif not enough:
                    health[ref] = NeuronHealth(HealthState.INSUFFICIENT_DATA)
                elif ref in recovered:
                    health[ref] = NeuronHealth(HealthState.RECOVERED)
                else:
                    health[ref] = NeuronHealth(HealthState.HEALTHY, worst)
        return health
