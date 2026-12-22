"""Events emitted by a training loop and the callback interface."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from neuroscope.contracts.layers import FloatArray
from neuroscope.contracts.models import InspectableModel


@dataclass(frozen=True, slots=True)
class TrainBegin:
    """Training is about to start (or restart from epoch 1)."""

    model: InspectableModel
    X: FloatArray
    y: FloatArray
    epochs: int
    batch_size: int
    validation_data: tuple[FloatArray, FloatArray] | None = None


@dataclass(frozen=True, slots=True)
class BatchEnd:
    """One parameter update was attempted. ``epoch`` and ``batch`` start at 1.

    ``gradients_finite`` is false when any parameter gradient was NaN or
    infinite. The training loop does not apply such an update.
    """

    model: InspectableModel
    epoch: int
    batch: int
    loss: float
    gradients_finite: bool


@dataclass(frozen=True, slots=True)
class EpochEnd:
    """One pass over the training data finished.

    ``metrics`` uses the keys ``loss``, ``accuracy``, ``val_loss`` and
    ``val_accuracy``; a key is absent when it does not apply.
    Call ``request_stop()`` to end training after this epoch.
    """

    model: InspectableModel
    epoch: int
    metrics: Mapping[str, float]
    learning_rate: float
    request_stop: Callable[[], None]


@dataclass(frozen=True, slots=True)
class TrainEnd:
    """Training finished. ``reason`` is a short human-readable explanation."""

    model: InspectableModel
    epochs_completed: int
    reason: str


@runtime_checkable
class TrainingCallback(Protocol):
    """Receives training events. Subclass :class:`Callback` for no-op defaults."""

    def on_train_begin(self, event: TrainBegin) -> None:
        """Handle the start of training."""

    def on_batch_end(self, event: BatchEnd) -> None:
        """Handle the end of a batch."""

    def on_epoch_end(self, event: EpochEnd) -> None:
        """Handle the end of an epoch."""

    def on_train_end(self, event: TrainEnd) -> None:
        """Handle the end of training."""


class Callback:
    """A :class:`TrainingCallback` that ignores every event."""

    def on_train_begin(self, event: TrainBegin) -> None:
        """Do nothing."""

    def on_batch_end(self, event: BatchEnd) -> None:
        """Do nothing."""

    def on_epoch_end(self, event: EpochEnd) -> None:
        """Do nothing."""

    def on_train_end(self, event: TrainEnd) -> None:
        """Do nothing."""
