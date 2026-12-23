"""Small classification and regression datasets.

Needs scikit-learn: install ``neuroscope-core[datasets]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Literal

import numpy as np

from neuroscope.contracts import FloatArray

DATASETS = ("xor", "two_moons", "circles")
MULTICLASS_DATASETS = ("iris", "blobs", "spirals")
REGRESSION_DATASETS = ("linear", "sine")
Task = Literal["binary", "multiclass", "regression"]


@dataclass(frozen=True, slots=True)
class Dataset:
    """Training and validation data with the scaling that was applied.

    ``mean`` and ``scale`` come from the training rows only, so nothing about
    the validation rows leaks into training.
    """

    name: str
    X_train: FloatArray
    y_train: FloatArray
    X_val: FloatArray
    y_val: FloatArray
    mean: FloatArray
    scale: FloatArray
    task: Task = "binary"
    feature_names: tuple[str, ...] = ("x1", "x2")
    class_names: tuple[str, ...] = ("0", "1")


def load_dataset(
    name: str,
    *,
    samples: int = 500,
    noise: float = 0.2,
    seed: int = 42,
    validation_split: float = 0.25,
    normalize: bool = True,
) -> Dataset:
    """Create a dataset. The same arguments always give the same data.

    Iris ignores samples and noise. Targets are single float64 columns.
    XOR is the four exact input combinations, so it ignores the other options
    and uses the same rows for training and validation: its "validation"
    accuracy measures fit, not generalization.
    """
    if name == "xor":
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
        y = np.array([[0], [1], [1], [0]], dtype=np.float64)
        return Dataset(name, X, y, X.copy(), y.copy(), np.zeros(2), np.ones(2))
    names = DATASETS + MULTICLASS_DATASETS + REGRESSION_DATASETS
    if name not in names:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {sorted(names)}.")
    if name == "iris":
        samples = 150
    else:
        if (
            isinstance(samples, bool)
            or not isinstance(samples, int | np.integer)
            or samples < 10
        ):
            raise ValueError("samples must be an integer of at least 10.")
        if (
            not isinstance(noise, int | float | np.integer | np.floating)
            or not np.isfinite(noise)
            or noise < 0
        ):
            raise ValueError("noise must be finite and non-negative.")
    if (
        not isinstance(validation_split, float | np.floating)
        or not 0 < validation_split < 1
    ):
        raise ValueError("validation_split must be between 0 and 1.")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int | np.integer)
        or not 0 <= seed < 2**32
    ):
        raise ValueError("seed must be an integer from 0 to 2**32 - 1.")
    task: Task = "binary"
    features: tuple[str, ...] = ("x",) if name == "sine" else ("x1", "x2")
    classes: tuple[str, ...] = ("0", "1")
    if name in MULTICLASS_DATASETS:
        task = "multiclass"
        classes = ("0", "1", "2")
    elif name in REGRESSION_DATASETS:
        task = "regression"
        classes = ()
    val_size = ceil(samples * validation_split)
    if min(val_size, samples - val_size) < max(1, len(classes)):
        raise ValueError(
            "Adjust validation_split or samples. Each split needs "
            "one row per class or one row for regression."
        )

    from sklearn.model_selection import train_test_split

    if name == "iris":
        from sklearn.datasets import load_iris

        iris = load_iris()
        X, y = iris.data, iris.target
        features = tuple(iris.feature_names)
        classes = tuple(map(str, iris.target_names))
    else:
        X, y = _generate(name, samples, noise, seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=validation_split,
        random_state=seed,
        stratify=y if classes else None,
    )
    mean = X_train.mean(axis=0) if normalize else np.zeros(X.shape[1])
    scale = X_train.std(axis=0) if normalize else np.ones(X.shape[1])
    scale[scale == 0] = 1
    return Dataset(
        name=name,
        X_train=(X_train - mean) / scale,
        y_train=y_train.astype(np.float64)[:, None],
        X_val=(X_val - mean) / scale,
        y_val=y_val.astype(np.float64)[:, None],
        mean=mean,
        scale=scale,
        task=task,
        feature_names=features,
        class_names=classes,
    )


def _generate(
    name: str, samples: int, noise: float, seed: int
) -> tuple[FloatArray, FloatArray]:
    """Draw raw synthetic samples before splitting or standardizing."""
    if name in DATASETS:
        from sklearn.datasets import make_circles, make_moons

        if name == "two_moons":
            X, y = make_moons(samples, noise=noise, random_state=seed)
        else:
            X, y = make_circles(samples, noise=noise, factor=0.5, random_state=seed)
        return X, y

    rng = np.random.default_rng(seed)
    if name in MULTICLASS_DATASETS:
        labels = np.arange(samples) % 3
        angle = labels * (2 * np.pi / 3)
        if name == "blobs":
            centers = 2 * np.column_stack((np.cos(angle), np.sin(angle)))
            points = centers + rng.normal(0, noise, centers.shape)
        else:
            radius = rng.uniform(0.15, 1, samples)
            angle += np.pi * radius + rng.normal(0, noise, samples)
            points = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
        return points, labels.astype(np.float64)
    if name == "linear":
        X = rng.uniform(-1, 1, (samples, 2))
        signal = 2 * X[:, 0] - X[:, 1] + 0.5
    else:
        X = rng.uniform(-np.pi, np.pi, (samples, 1))
        signal = np.sin(X[:, 0])
    return X, signal + rng.normal(0, noise, samples)
