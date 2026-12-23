"""Everything needed to reproduce a Studio run, as plain data."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from neuroscope.core import LOSSES, OPTIMIZERS, Dense, Network
from neuroscope.core.datasets import Dataset, load_dataset
from neuroscope.monitor import (
    DeadNeuronDetector,
    Monitor,
    RedundantNeuronDetector,
    WeightOutlierDetector,
    default_detectors,
)
from neuroscope.monitor.detectors import Detector
from neuroscope.studio import limits
from neuroscope.studio.tasks import ALL_DATASETS, inputs_for, output_for

DETECTORS = tuple(d.name for d in default_detectors())


@dataclass(frozen=True, slots=True)
class LayerConfig:
    """One hidden layer."""

    units: int = 8
    activation: str = "relu"
    bias_init: float = 0.0

    def __post_init__(self) -> None:
        """Reject values that Studio cannot show."""
        limits.UNITS.check(self.units)
        limits.BIAS.check(self.bias_init)


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Arguments of ``load_dataset``."""

    name: str = "two_moons"
    samples: int = 500
    noise: float = 0.2
    seed: int = 42
    validation_split: float = 0.25
    normalize: bool = True

    def __post_init__(self) -> None:
        """Reject values that Studio cannot show."""
        if self.name not in ALL_DATASETS:
            raise ValueError(f"Unknown dataset {self.name!r}.")
        limits.SAMPLES.check(self.samples)
        limits.NOISE.check(self.noise)
        limits.SEED.check(self.seed)
        limits.VALIDATION_SPLIT.check(self.validation_split)
        if not isinstance(self.normalize, bool):
            raise ValueError("normalize must be true or false.")

    def load(self) -> Dataset:
        """Create the dataset."""
        return load_dataset(**asdict(self))


@dataclass(frozen=True, slots=True)
class MonitorConfig:
    """The diagnostic settings exposed in Studio."""

    interval: int = 1
    sample_size: int = 256
    dead_threshold: float = 0.99
    dead_patience: int = 5
    outlier_threshold: float = 3.5
    correlation_threshold: float = 0.98
    enabled: tuple[str, ...] = DETECTORS

    def build(self) -> Monitor:
        """Create a monitor with these settings."""
        custom: dict[str, Detector] = {
            d.name: d
            for d in (
                DeadNeuronDetector(self.dead_threshold, self.dead_patience),
                WeightOutlierDetector(self.outlier_threshold),
                RedundantNeuronDetector(self.correlation_threshold),
            )
        }
        return Monitor(
            interval=self.interval,
            sample_size=self.sample_size,
            detectors=[
                custom.get(d.name, d)
                for d in default_detectors()
                if d.name in self.enabled
            ],
        )


@dataclass(frozen=True, slots=True)
class RunConfig:
    """A complete, reproducible run.

    The dataset decides how many inputs the network has, its output layer, and
    which losses suit it.
    """

    data: DataConfig = field(default_factory=DataConfig)
    hidden: tuple[LayerConfig, ...] = (LayerConfig(16), LayerConfig(8))
    optimizer: str = "sgd"
    loss: str = "binary_crossentropy"
    learning_rate: float = 0.1
    batch_size: int = 32
    epochs: int = 100
    seed: int = 42

    def __post_init__(self) -> None:
        """Reject settings that cannot be trained."""
        limits.HIDDEN_LAYERS.check(len(self.hidden))
        limits.LEARNING_RATE.check(self.learning_rate)
        limits.BATCH_SIZE.check(self.batch_size)
        limits.EPOCHS.check(self.epochs)
        limits.SEED.check(self.seed)
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"Unknown optimizer {self.optimizer!r}.")
        if self.loss not in LOSSES:
            raise ValueError(f"Unknown loss {self.loss!r}.")
        losses = output_for(self.data.name).losses
        if self.loss not in losses:
            raise ValueError(
                f"{self.loss} does not suit the {self.data.name} dataset. "
                f"Use {' or '.join(losses)}."
            )
        self.build()  # Core validates activations.

    def build(self) -> Network:
        """Create the compiled, untrained network."""
        output = output_for(self.data.name)
        network = Network(inputs_for(self.data.name), seed=self.seed)
        for layer in self.hidden:
            network.add(Dense(layer.units, layer.activation, bias_init=layer.bias_init))
        network.add(Dense(output.units, output.activation))
        network.compile(self.optimizer, self.loss, self.learning_rate)
        return network

    def with_data(self, data: DataConfig) -> RunConfig:
        """Use other data, changing the loss only if it would no longer suit."""
        losses = output_for(data.name).losses
        loss = self.loss if self.loss in losses else losses[0]
        return replace(self, data=data, loss=loss)

    def to_json(self) -> str:
        """Serialize to readable JSON."""
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> RunConfig:
        """Load a configuration, raising ``ValueError`` if it is invalid."""
        try:
            raw: dict[str, Any] = json.loads(text)
            data = DataConfig(**raw.pop("data"))
            hidden = tuple(LayerConfig(**layer) for layer in raw.pop("hidden"))
            return cls(data=data, hidden=hidden, **raw)
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"Not a NeuroScope configuration: {error}") from error


HEALTHY = RunConfig()
PRESETS: dict[str, tuple[str, RunConfig]] = {
    "Healthy Two Moons": (
        "A small ReLU network that learns the task and ends with no flagged "
        "neurons. One goes almost silent early on, then recovers.",
        HEALTHY,
    ),
    "Dead neurons": (
        "The same network, but every first-layer bias starts at -3. Some "
        "neurons never activate, so they never learn.",
        replace(HEALTHY, hidden=(LayerConfig(16, bias_init=-3.0), LayerConfig(8))),
    ),
    "XOR": (
        "Four points that no straight line can separate.",
        RunConfig(
            data=DataConfig("xor"),
            hidden=(LayerConfig(8, "tanh"),),
            optimizer="adam",
            learning_rate=0.05,
            batch_size=4,
            epochs=300,
        ),
    ),
    "Iris": (
        "Tell three species of flower apart from four measurements.",
        RunConfig(
            data=DataConfig("iris"),
            hidden=(LayerConfig(16, "tanh"),),
            optimizer="adam",
            loss="categorical_crossentropy",
            learning_rate=0.01,
        ),
    ),
    "Spirals": (
        "Three interleaved spiral arms. The boundary has to curl around itself.",
        RunConfig(
            data=DataConfig("spirals"),
            hidden=(LayerConfig(16, "tanh"), LayerConfig(16, "tanh")),
            optimizer="adam",
            loss="categorical_crossentropy",
            learning_rate=0.01,
        ),
    ),
    "Sine wave": (
        "Predict a number instead of a class, by fitting a noisy curve.",
        RunConfig(
            data=DataConfig("sine"),
            hidden=(LayerConfig(16, "tanh"),),
            optimizer="adam",
            loss="mse",
            learning_rate=0.01,
        ),
    ),
}
