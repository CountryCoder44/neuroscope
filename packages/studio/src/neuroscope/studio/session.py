"""One interactive training run. Contains no Streamlit code."""

from __future__ import annotations

import time
from enum import StrEnum

from neuroscope.contracts import NetworkObservation
from neuroscope.studio.config import MonitorConfig, RunConfig


class Status(StrEnum):
    """Where a run is in its life."""

    READY = "Ready"
    RUNNING = "Running"
    PAUSED = "Paused"
    FINISHED = "Finished"


class TrainingSession:
    """A network, its trainer, and its monitor, advanced in short slices.

    Streamlit reruns a script on every interaction, so training happens in
    slices between reruns. Pausing is simply not asking for the next slice.
    """

    def __init__(self, config: RunConfig, monitoring: MonitorConfig) -> None:
        """Build everything from configuration."""
        self.config = config
        self.monitoring = monitoring
        self.data = config.data.load()
        self.network = config.build()
        self.monitor = monitoring.build()
        self.trainer = self.network.trainer(
            self.data.X_train,
            self.data.y_train,
            epochs=config.epochs,
            batch_size=config.batch_size,
            validation_data=(self.data.X_val, self.data.y_val),
            callbacks=[self.monitor],
        )
        self.training_seconds = 0.0
        self._running = False

    @property
    def status(self) -> Status:
        """The current state."""
        if self.trainer.finished:
            return Status.FINISHED
        if self._running:
            return Status.RUNNING
        return Status.PAUSED if self.trainer.epoch else Status.READY

    @property
    def metrics(self) -> dict[str, float]:
        """The latest epoch's metrics, or nothing before training."""
        epochs = self.trainer.history.epochs
        return epochs[-1] if epochs else {}

    def start(self) -> None:
        """Start or resume."""
        self._running = not self.trainer.finished

    def pause(self) -> None:
        """Stop advancing until started again."""
        self._running = False

    def stop(self) -> None:
        """End the run for good, keeping its results."""
        self._running = False
        self.trainer.stop()

    def advance(self, seconds: float = 0.2) -> None:
        """If running, train at least one epoch and about this long in total."""
        began = time.perf_counter()
        while self._running:
            self.trainer.run_epoch()
            self._running = not self.trainer.finished
            if time.perf_counter() - began >= seconds:
                break
        self.training_seconds += time.perf_counter() - began

    def observe(self) -> NetworkObservation:
        """Observe the network as it is now, on the validation data."""
        return self.network.inspect(self.data.X_val, self.data.y_val)
