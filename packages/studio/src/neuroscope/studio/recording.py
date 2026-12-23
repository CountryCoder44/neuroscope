"""Keeps the network's parameters as it trains, so that training can be replayed."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from neuroscope.contracts import (
    Callback,
    EpochEnd,
    FloatArray,
    HealthState,
    NeuronRef,
    TrainBegin,
)
from neuroscope.core import Network
from neuroscope.monitor import Monitor, NeuronHealth

MAX_FRAMES = 250
MAX_BYTES = 64_000_000


@dataclass(frozen=True, slots=True)
class Frame:
    """The network after one epoch. Epoch 0 is before training."""

    epoch: int
    parameters: tuple[FloatArray, ...]
    health: Mapping[NeuronRef, NeuronHealth]

    @property
    def flagged(self) -> int:
        """How many neurons were flagged at the time."""
        return sum(h.state is HealthState.FLAGGED for h in self.health.values())


class Recording(Callback):
    """Records frames within a fixed amount of memory.

    When it is full, every second frame is dropped and only every second epoch
    is recorded from then on, so frames stay evenly spaced however long the run.
    Must come after ``monitor`` in the callbacks, to record its new conclusions.
    """

    def __init__(
        self,
        network: Network,
        monitor: Monitor,
        max_frames: int = MAX_FRAMES,
        max_bytes: int = MAX_BYTES,
        start: int = 0,
    ) -> None:
        """Start empty. ``start`` is the epoch a resumed run continues from."""
        self.epoch = self._start = start
        self.interval = 1
        self._network, self._monitor = network, monitor
        size = sum(p.nbytes for p in network.parameters)
        self._limit = max(2, min(max_frames, max_bytes // size))
        self._frames: list[Frame] = []

    @property
    def started(self) -> bool:
        """Whether any training has been recorded."""
        return self.epoch > self._start

    def on_train_begin(self, event: TrainBegin) -> None:
        """Record the starting point."""
        self.epoch, self.interval = self._start, 1
        self._frames = [self._frame()]

    def on_epoch_end(self, event: EpochEnd) -> None:
        """Record this epoch if it is due."""
        self.epoch = event.epoch
        if len(self._frames) >= self._limit and self.epoch % self.interval == 0:
            self.interval *= 2
            self._frames = [f for f in self._frames if f.epoch % self.interval == 0]
        if self.epoch % self.interval == 0:
            self._frames.append(self._frame())

    def frames(self) -> list[Frame]:
        """Return the recorded frames, always ending with the latest epoch."""
        if not self._frames or self._frames[-1].epoch == self.epoch:
            return list(self._frames)
        return [*self._frames, self._frame()]

    def _frame(self) -> Frame:
        return Frame(
            self.epoch,
            tuple(p.copy() for p in self._network.parameters),
            self._monitor.report().health,
        )
