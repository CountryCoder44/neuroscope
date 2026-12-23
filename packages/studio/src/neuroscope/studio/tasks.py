"""What each kind of problem needs from a network, and how to label its data."""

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


@dataclass(frozen=True, slots=True)
class Output:
    """The output layer for a problem, and the losses that suit it."""

    task: Task
    units: int
    activation: str
    losses: tuple[str, ...]
    description: str


def output_for(class_names: tuple[str, ...]) -> Output:
    """Return the output layer for these classes, or for a number if there are none."""
    count = len(class_names)
    if not count:
        text = "1 linear neuron, the predicted number"
        return Output("regression", 1, "linear", ("mse",), text)
    if count == 2:
        text = f"1 sigmoid neuron, the probability of {class_label(class_names[1])}"
        both = ("binary_crossentropy", "mse")
        return Output("binary", 1, "sigmoid", both, text)
    text = f"{count} softmax neurons, one probability per class"
    losses = ("categorical_crossentropy",)
    return Output("multiclass", count, "softmax", losses, text)


def dataset_label(name: str) -> str:
    """Turn ``two_moons`` into ``Two Moons``."""
    return "XOR" if name == "xor" else name.replace("_", " ").title()


def class_label(name: str) -> str:
    """Turn the class name ``0`` into ``Class 0``, and shorten long names."""
    if name.isdigit():
        return f"Class {name}"
    return name if len(name) <= 18 else f"{name[:17]}…"


def axis_label(data: Dataset, feature: int) -> str:
    """Name a feature, saying so when its values are no longer in its own units."""
    raw = data.mean[feature] == 0 and data.scale[feature] == 1
    name = data.feature_names[feature]
    return name if raw else f"{name}, scaled"


def target_label(data: Dataset) -> str:
    """Name the target, saying so when its values are no longer in its own units."""
    raw = data.target_mean == 0 and data.target_scale == 1
    return data.target_name if raw else f"{data.target_name}, scaled"
