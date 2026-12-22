"""Small two-dimensional classification datasets.

Needs scikit-learn: install ``neuroscope-core[datasets]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import FloatArray

DATASETS = ("xor", "two_moons", "circles")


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

    XOR is the four exact input combinations, so it ignores the other options
    and uses the same rows for training and validation: its "validation"
    accuracy measures fit, not generalization.
    """
    if name == "xor":
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
        y = np.array([[0], [1], [1], [0]], dtype=np.float64)
        return Dataset(name, X, y, X.copy(), y.copy(), np.zeros(2), np.ones(2))
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {sorted(DATASETS)}.")
    if samples < 10:
        raise ValueError("samples must be at least 10.")
    if noise < 0:
        raise ValueError("noise must not be negative.")
    if not 0 < validation_split < 1:
        raise ValueError("validation_split must be between 0 and 1.")

    from sklearn.datasets import make_circles, make_moons
    from sklearn.model_selection import train_test_split

    if name == "two_moons":
        X, y = make_moons(samples, noise=noise, random_state=seed)
    else:
        X, y = make_circles(samples, noise=noise, factor=0.5, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=validation_split, random_state=seed, stratify=y
    )
    mean = X_train.mean(axis=0) if normalize else np.zeros(2)
    scale = X_train.std(axis=0) if normalize else np.ones(2)
    return Dataset(
        name=name,
        X_train=(X_train - mean) / scale,
        y_train=y_train.astype(np.float64)[:, None],
        X_val=(X_val - mean) / scale,
        y_val=y_val.astype(np.float64)[:, None],
        mean=mean,
        scale=scale,
    )
