"""What each kind of problem needs from a network."""

from __future__ import annotations

from dataclasses import dataclass

from neuroscope.core.datasets import (
    DATASETS,
    MULTICLASS_DATASETS,
    REGRESSION_DATASETS,
    Dataset,
    Task,
)

ALL_DATASETS = DATASETS + MULTICLASS_DATASETS + REGRESSION_DATASETS
_INPUTS = {"iris": 4, "sine": 1}


@dataclass(frozen=True, slots=True)
class Output:
    """The output layer for one kind of problem, and the losses that suit it."""

    task: Task
    units: int
    activation: str
    losses: tuple[str, ...]
    description: str


_BINARY = Output(
    "binary",
    1,
    "sigmoid",
    ("binary_crossentropy", "mse"),
    "1 sigmoid neuron, the probability of class 1",
)
_MULTICLASS = Output(
    "multiclass",
    3,
    "softmax",
    ("categorical_crossentropy",),
    "3 softmax neurons, one probability per class",
)
_REGRESSION = Output(
    "regression", 1, "linear", ("mse",), "1 linear neuron, the predicted number"
)


def output_for(dataset: str) -> Output:
    """Return the output layer a dataset needs."""
    if dataset in MULTICLASS_DATASETS:
        return _MULTICLASS
    return _REGRESSION if dataset in REGRESSION_DATASETS else _BINARY


def inputs_for(dataset: str) -> int:
    """Return how many features a dataset has."""
    return _INPUTS.get(dataset, 2)


def dataset_label(name: str) -> str:
    """Turn ``two_moons`` into ``Two Moons``."""
    return "XOR" if name == "xor" else name.replace("_", " ").title()


def class_label(name: str) -> str:
    """Turn the class name ``0`` into ``Class 0``, and leave real names alone."""
    return f"Class {name}" if name.isdigit() else name


def axis_label(data: Dataset, feature: int) -> str:
    """Name a feature, saying so when its values are no longer in its own units."""
    raw = data.mean[feature] == 0 and data.scale[feature] == 1
    name = data.feature_names[feature]
    return name if raw else f"{name}, scaled"
