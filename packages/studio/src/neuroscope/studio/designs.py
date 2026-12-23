"""Independent training trials with a shared split and paired network seeds."""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median

import numpy as np

from neuroscope.studio import limits
from neuroscope.studio.config import LayerConfig, MonitorConfig, RunConfig
from neuroscope.studio.session import TrainingSession

Design = tuple[LayerConfig, ...]


def label(design: Design) -> str:
    """Describe the hidden layers in order."""
    return ", ".join(f"{h.units} {h.activation}" for h in design) or "No hidden layers"


@dataclass(frozen=True)
class Trial:
    """Measurements for one seed, with missing scores on failure."""

    design: str
    seed: int
    parameters: int
    epochs: int
    seconds: float
    val_loss: float | None = None
    val_accuracy: float | None = None
    flagged: int | None = None
    failure: str | None = None


@dataclass(frozen=True)
class Spread:
    """Median and observed extremes across successful seeds."""

    middle: float
    low: float
    high: float


def spread(values: list[float]) -> Spread:
    """Summarize one measurement."""
    return Spread(median(values), min(values), max(values))


def conclusion(losses: dict[str, Spread]) -> str:
    """Compare the lowest median against every competing range."""
    name = min(losses, key=lambda key: losses[key].middle)
    if any(v.low <= losses[name].high for k, v in losses.items() if k != name):
        return (
            "The difference in validation loss is within the variation between seeds."
        )
    return f"{name} had the lowest validation loss across the tested seeds."


class Comparison:
    """Advance one isolated run at a time, keeping only completed measurements."""

    def __init__(
        self,
        config: RunConfig,
        monitoring: MonitorConfig,
        designs: tuple[Design, ...],
        seeds: tuple[int, ...],
    ) -> None:
        """Validate the plan before starting any training."""
        limits.DESIGNS.check(len(designs))
        limits.DESIGN_SEEDS.check(len(seeds))
        for seed in seeds:
            limits.SEED.check(seed)
        if len(set(seeds)) != len(seeds) or len(set(designs)) != len(designs):
            raise ValueError("Choose different designs and distinct seeds.")
        self.total = config.epochs * len(designs) * len(seeds)
        limits.DESIGN_EPOCHS.check(self.total)
        self.config = config
        self.monitoring = monitoring
        self.designs = designs
        self.seeds = seeds
        self.results: list[Trial] = []
        self.active: TrainingSession | None = None
        self.cancelled = False

    @property
    def running(self) -> bool:
        """Whether there is another epoch to try."""
        return not self.cancelled and len(self.results) < len(self.designs) * len(
            self.seeds
        )

    def cancel(self) -> None:
        """Release the unfinished network and keep all finished trials."""
        self.cancelled = True
        self.active = None

    def advance(self, seconds: float = 0.2) -> None:
        """Train for roughly the budget, yielding at least once per trial."""
        if not self.running:
            return
        start = time.perf_counter()
        i, j = divmod(len(self.results), len(self.seeds))
        if self.active is None:
            config = replace(self.config, hidden=self.designs[i], seed=self.seeds[j])
            self.active = TrainingSession(config, self.monitoring)
            self.active.start()
        run = self.active
        failure = None
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                while not run.trainer.finished:
                    # Include the last epoch even if it falls between snapshots.
                    if run.trainer.epoch + 1 == run.config.epochs:
                        run.monitor.interval = 1
                    run.advance(0)
                    reason = run.trainer.history.stop_reason
                    if reason and reason != "Completed all epochs":
                        failure = reason
                        break
                    if not all(math.isfinite(x) for x in run.metrics.values()):
                        failure = "Non-finite metrics"
                        break
                    if (
                        not run.trainer.finished
                        and time.perf_counter() - start >= seconds
                    ):
                        return
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
            failure = str(error) or type(error).__name__
        trial = Trial(
            label(run.config.hidden),
            run.config.seed,
            run.network.parameter_count,
            run.trainer.epoch,
            run.training_seconds,
            failure=failure,
        )
        if not failure:
            trial = replace(
                trial,
                val_loss=run.metrics["val_loss"],
                val_accuracy=run.metrics.get("val_accuracy"),
                flagged=len(run.monitor.report().flagged_neurons()),
            )
        self.results.append(trial)
        self.active = None


def export(trials: list[Trial], path: Path) -> None:
    """Write full precision per-seed results, including failed attempts."""
    rows = [asdict(t) for t in trials]
    if path.suffix == ".json":
        path.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    else:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
