"""Repeatable training, diagnostics, memory and inference workloads."""

import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from neuroscope.contracts import FloatArray
from neuroscope.core import Dense, Network
from neuroscope.monitor import Monitor
from neuroscope.monitor.detectors import LayerContext
from neuroscope.monitor.monitor import RECENT_EPOCHS
from neuroscope.monitor.statistics import NetworkSnapshot, compute_statistics

SEED = 42
REPEATS = 7
INTERVALS = (0, 1, 10)
BATCH = 32
Samples = dict[str, list[float]]


def measure(tasks: dict[str, Callable[[], object]], loops: int = 1) -> Samples:
    """Rotate the starting task after each round and discard the warm-up."""
    samples: Samples = {name: [] for name in tasks}
    names = list(tasks)
    for turn in range(REPEATS + 1):
        for name in names:
            task = tasks[name]
            start = perf_counter()
            for _ in range(loops):
                task()
            elapsed = perf_counter() - start
            if turn:
                samples[name].append(elapsed * 1e6 / loops)
        names = names[1:] + names[:1]
    return samples


@dataclass
class Workload:
    """One seeded XOR workload shared across variants."""

    width: int
    epochs: int
    x: FloatArray
    y: FloatArray

    def model(self) -> Network:
        """Create a fresh network with identical initialization."""
        model = Network(input_size=2, seed=SEED)
        model.add(Dense(self.width, activation="relu"))
        model.add(Dense(self.width, activation="relu"))
        model.add(Dense(1, activation="sigmoid"))
        model.compile(optimizer="sgd", loss="binary_crossentropy", learning_rate=0.1)
        return model

    def training(self, memory: bool) -> tuple[Samples, Samples]:
        """Measure either epoch time or traced peak and retained history in KiB."""
        values: Samples = {str(i): [] for i in INTERVALS}
        retained: Samples = {"1": [], "10": []}
        reference = None
        for turn in range(REPEATS + 1):
            offset = turn % len(INTERVALS)
            for interval in INTERVALS[offset:] + INTERVALS[:offset]:
                model = self.model()
                monitor = Monitor(interval=interval, seed=SEED) if interval else None
                trainer = model.trainer(
                    self.x,
                    self.y,
                    epochs=self.epochs,
                    batch_size=BATCH,
                    callbacks=[monitor] if monitor else [],
                )
                if memory:
                    tracemalloc.start()
                    try:
                        trainer.run()
                        current, peak = tracemalloc.get_traced_memory()
                        value = peak / 1024
                        if monitor:
                            monitor.history.clear()
                            released = current - tracemalloc.get_traced_memory()[0]
                            if turn:
                                retained[str(interval)].append(released / 1024)
                    finally:
                        tracemalloc.stop()
                else:
                    start = perf_counter()
                    trainer.run()
                    value = (perf_counter() - start) * 1000 / self.epochs
                if trainer.history.stop_reason != "Completed all epochs":
                    raise RuntimeError("Training failed to complete")
                params = tuple(p.tobytes() for p in model.parameters)
                if reference is None:
                    reference = params
                elif params != reference:
                    raise RuntimeError("Trained parameters differ bit for bit")
                if turn:
                    values[str(interval)].append(value)
        return values, retained

    def components(self) -> tuple[Samples, Samples]:
        """Replay final diagnostic operations and predict on the same network."""
        model = self.model()
        monitor = Monitor(seed=SEED)
        trainer = model.trainer(
            self.x, self.y, epochs=self.epochs, batch_size=BATCH, callbacks=[monitor]
        )
        for _ in range(self.epochs - 1):
            trainer.run_epoch()
        rows = np.sort(
            np.random.default_rng(SEED).choice(
                len(self.x), min(len(self.x), monitor.sample_size), replace=False
            )
        )
        x, y = self.x[rows], self.y[rows]
        previous = model.inspect(x, y)
        recent: list[NetworkSnapshot] = list(monitor.history)[-RECENT_EPOCHS:]
        trainer.run_epoch()
        observation = model.inspect(x, y)
        stats = monitor.history[-1].layers

        def detect() -> object:
            return [
                finding
                for i, layer in enumerate(observation.layers)
                for detector in monitor.detectors
                for finding in detector.detect(
                    LayerContext(
                        observation=layer,
                        statistics=stats[i],
                        enough_samples=len(x) >= monitor.min_samples,
                        network=stats,
                        earlier=tuple(s.layers[i] for s in recent),
                    )
                )
            ]

        stages = measure(
            {
                "Observation": lambda: model.inspect(x, y),
                "Statistics": lambda: tuple(
                    compute_statistics(layer, before)
                    for layer, before in zip(
                        observation.layers, previous.layers, strict=True
                    )
                ),
                "Detectors": detect,
            }
        )
        mask = {0: [0], 1: [0]}
        prediction = measure(
            {
                "Enabled": lambda: model.predict(self.x),
                "Disabled": lambda: model.predict(self.x, disabled=mask),
            },
            loops=20,
        )
        return stages, prediction
