"""Where a run's data comes from, as plain settings that can be saved."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from neuroscope.core.datasets import Dataset, load_dataset
from neuroscope.core.tables import Table
from neuroscope.studio import limits
from neuroscope.studio.tasks import ALL_DATASETS, Output, dataset_label, output_for

_INPUTS = {"iris": 4, "sine": 1}


@dataclass(frozen=True, slots=True)
class DataConfig:
    """A built-in dataset: the arguments of ``load_dataset``."""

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
        _check_split(self)

    @property
    def label(self) -> str:
        """The name to show."""
        return dataset_label(self.name)

    @property
    def inputs(self) -> int:
        """How many features there are."""
        return _INPUTS.get(self.name, 2)

    @property
    def output(self) -> Output:
        """The output layer this data needs."""
        if self.name in ("linear", "sine"):
            return output_for(())
        three = self.name in ("iris", "blobs", "spirals")
        return output_for(("0", "1", "2") if three else ("0", "1"))

    def load(self) -> Dataset:
        """Create the dataset."""
        return load_dataset(**asdict(self))

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as plain data."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TableConfig:
    """Chosen columns of the user's own table.

    Saved settings name the file and identify its content, but never contain
    the rows, so sharing a model or configuration does not share the data.
    """

    table: Table
    features: tuple[str, ...]
    target: str
    predict_number: bool = False
    seed: int = 42
    validation_split: float = 0.25
    normalize: bool = True

    def __post_init__(self) -> None:
        """Reject columns that cannot be used, explaining why."""
        if not isinstance(self.predict_number, bool):
            raise ValueError("predict_number must be true or false.")
        _check_split(self)
        self.load()

    @property
    def label(self) -> str:
        """The name to show."""
        return self.table.name

    @property
    def inputs(self) -> int:
        """How many features there are."""
        return len(self.features)

    @property
    def output(self) -> Output:
        """The output layer this data needs."""
        if self.predict_number:
            return output_for(())
        return output_for(self.table.class_names(self.target))

    def load(self) -> Dataset:
        """Create the dataset."""
        return self.table.dataset(
            self.features,
            self.target,
            predict_number=self.predict_number,
            seed=self.seed,
            validation_split=self.validation_split,
            normalize=self.normalize,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as plain data, without the rows."""
        return {
            "file": self.table.name,
            "digest": self.table.digest,
            "features": list(self.features),
            "target": self.target,
            "predict_number": self.predict_number,
            "seed": self.seed,
            "validation_split": self.validation_split,
            "normalize": self.normalize,
        }


Source = DataConfig | TableConfig


def source_from_dict(raw: dict[str, Any], table: Table | None = None) -> Source:
    """Restore settings. The user's own data must be given as ``table``."""
    if "digest" not in raw:
        return DataConfig(**raw)
    settings = dict(raw)
    file, digest = settings.pop("file"), settings.pop("digest")
    if table is None or table.digest != digest:
        raise ValueError(
            f"It was made with your own file, {str(file)[:80]}. On the Datasets page, "
            "open that file and use it, then try again."
        )
    features = settings.pop("features")
    if not isinstance(features, list):
        raise ValueError("features must be a list.")
    return TableConfig(table=table, features=tuple(features), **settings)


def _check_split(config: Source) -> None:
    limits.SEED.check(config.seed)
    limits.VALIDATION_SPLIT.check(config.validation_split)
    if not isinstance(config.normalize, bool):
        raise ValueError("normalize must be true or false.")
