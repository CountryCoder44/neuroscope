"""Mini-batch training that can be advanced one epoch at a time."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from neuroscope.contracts import (
    BatchEnd,
    EpochEnd,
    FloatArray,
    TrainBegin,
    TrainEnd,
    TrainingCallback,
)
from neuroscope.core.optimizers import clip_by_global_norm

if TYPE_CHECKING:
    from neuroscope.core.network import Network


@dataclass(slots=True)
class History:
    """Metrics recorded after each epoch, and why training stopped."""

    epochs: list[dict[str, float]] = field(default_factory=list)
    stop_reason: str | None = None

    def __getitem__(self, metric: str) -> list[float]:
        """Return one metric across epochs, such as ``history["loss"]``."""
        return [e[metric] for e in self.epochs if metric in e]


@dataclass(frozen=True, slots=True)
class EarlyStopping:
    """Stop when ``metric`` has not dropped by ``min_delta`` for ``patience`` epochs."""

    patience: int = 10
    min_delta: float = 0.0
    metric: str = "val_loss"

    def should_stop(self, values: Sequence[float]) -> bool:
        """Decide from the metric's full history."""
        best, best_at = np.inf, 0
        for i, value in enumerate(values):
            if value < best - self.min_delta:
                best, best_at = value, i
        return bool(values) and len(values) - 1 - best_at >= self.patience


class Trainer:
    """Runs training for a compiled network.

    Interactive tools call :meth:`run_epoch` repeatedly, which makes pausing as
    simple as not calling it. A batch with a non-finite loss or gradient is not
    applied, and training stops at the end of that epoch.
    """

    def __init__(
        self,
        network: Network,
        X: FloatArray,
        y: FloatArray,
        *,
        epochs: int,
        batch_size: int,
        validation_data: tuple[FloatArray, FloatArray] | None,
        callbacks: Sequence[TrainingCallback],
        early_stopping: EarlyStopping | None,
        clip_norm: float | None,
        rng: np.random.Generator,
    ) -> None:
        """Use ``Network.trainer``, which validates the data."""
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be at least 1.")
        if clip_norm is not None and clip_norm <= 0:
            raise ValueError("clip_norm must be positive.")
        if (
            early_stopping
            and early_stopping.metric.startswith("val_")
            and validation_data is None
        ):
            raise ValueError("Early stopping on validation needs validation_data.")
        self.network = network
        self.X, self.y = X, y
        self.epochs, self.batch_size = epochs, batch_size
        self.validation_data = validation_data
        self.history = History()
        self._callbacks = callbacks
        self._early_stopping = early_stopping
        self._clip_norm = clip_norm
        self._rng = rng
        self._started = False
        self._in_epoch = False

    def add_callback(self, callback: TrainingCallback) -> None:
        """Add a callback, which runs after the others. Do so before training."""
        if self._started:
            raise RuntimeError("Add callbacks before training starts.")
        self._callbacks = (*self._callbacks, callback)

    def save_checkpoint(
        self, path: str | Path, metadata: dict[str, object] | None = None
    ) -> None:
        """Save a restartable snapshot between calls to run_epoch.

        ``metadata`` is any JSON data; ``read_metadata`` returns it.
        """
        from neuroscope.core.checkpoints import save

        if self._in_epoch:
            raise RuntimeError("Save checkpoints between epochs.")
        save(self, path, metadata)

    @classmethod
    def resume(
        cls,
        path: str | Path,
        X: ArrayLike,
        y: ArrayLike,
        *,
        validation_data: tuple[ArrayLike, ArrayLike] | None = None,
        callbacks: Sequence[TrainingCallback] = (),
        epochs: int | None = None,
    ) -> Trainer:
        """Restore training on the same rows with optional new callbacks and total."""
        from neuroscope.core.checkpoints import resume

        return resume(path, X, y, validation_data, callbacks, epochs)

    @property
    def epoch(self) -> int:
        """Number of completed epochs."""
        return len(self.history.epochs)

    @property
    def finished(self) -> bool:
        """Whether training has ended for any reason."""
        return self.history.stop_reason is not None

    def run(self) -> History:
        """Train until finished."""
        while not self.finished:
            self.run_epoch()
        return self.history

    def stop(self, reason: str = "Stopped by request") -> None:
        """End training now. Has no effect once finished."""
        if self.finished:
            return
        self.history.stop_reason = reason
        event = TrainEnd(self.network, self.epoch, reason)
        for callback in self._callbacks:
            callback.on_train_end(event)

    def run_epoch(self) -> dict[str, float]:
        """Train for one epoch and return its metrics.

        Metrics are measured with the parameters at the end of the epoch.
        """
        if self.finished:
            raise RuntimeError("Training has finished.")
        self._in_epoch = True
        metrics = self._advance()
        self._in_epoch = False
        return metrics

    def _advance(self) -> dict[str, float]:
        if not self._started:
            self._begin()
        epoch = self.epoch + 1
        failure = self._run_batches(epoch)
        metrics = self.network.evaluate(self.X, self.y)
        if self.validation_data:
            validation = self.network.evaluate(*self.validation_data)
            metrics |= {f"val_{name}": value for name, value in validation.items()}
        self.history.epochs.append(metrics)
        if not failure and not np.isfinite(metrics["loss"]):
            failure = f"Non-finite loss after epoch {epoch}"

        requested: list[bool] = []
        event = EpochEnd(
            model=self.network,
            epoch=epoch,
            metrics=metrics,
            learning_rate=self.network.optimizer.learning_rate,
            request_stop=lambda: requested.append(True),
        )
        for callback in self._callbacks:
            callback.on_epoch_end(event)
        self._maybe_stop(failure, bool(requested))
        return metrics

    def _begin(self) -> None:
        self._started = True
        event = TrainBegin(
            self.network,
            self.X,
            self.y,
            self.epochs,
            self.batch_size,
            self.validation_data,
        )
        for callback in self._callbacks:
            callback.on_train_begin(event)

    def _run_batches(self, epoch: int) -> str | None:
        """Update parameters batch by batch; return a reason if one failed."""
        order = self._rng.permutation(len(self.X))
        for number, start in enumerate(range(0, len(order), self.batch_size), 1):
            rows = order[start : start + self.batch_size]
            gradients = self.network.gradients(self.X[rows], self.y[rows])
            usable = gradients.finite and bool(np.isfinite(gradients.loss))
            if usable:
                if self._clip_norm is not None:
                    clip_by_global_norm(gradients.parameters, self._clip_norm)
                with np.errstate(over="ignore", invalid="ignore"):
                    self.network.optimizer.step(
                        self.network.parameters, gradients.parameters
                    )
            event = BatchEnd(
                self.network, epoch, number, gradients.loss, gradients.finite
            )
            for callback in self._callbacks:
                callback.on_batch_end(event)
            if not usable:
                return f"Non-finite values in epoch {epoch}, batch {number}"
        return None

    def _maybe_stop(self, failure: str | None, requested: bool) -> None:
        stopping = self._early_stopping
        if failure:
            self.stop(failure)
        elif requested:
            self.stop("Stopped by a callback")
        elif stopping and stopping.should_stop(self.history[stopping.metric]):
            self.stop(f"No improvement in {stopping.metric}")
        elif self.epoch >= self.epochs:
            self.stop("Completed all epochs")
