"""Splits and scales data without leaking validation rows into training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from neuroscope.contracts import FloatArray

Task = Literal["binary", "multiclass", "regression"]


@dataclass(frozen=True, slots=True)
class Dataset:
    """Training and validation data with the scaling that was applied.

    ``mean`` and ``scale`` come from the training rows only, so nothing about
    the validation rows leaks into training. ``target_mean`` and
    ``target_scale`` do the same for a scaled regression target.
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
    target_name: str = "target"
    target_mean: float = 0.0
    target_scale: float = 1.0


def prepare(
    name: str,
    X: FloatArray,
    y: FloatArray,
    *,
    task: Task,
    feature_names: tuple[str, ...],
    class_names: tuple[str, ...],
    seed: int,
    validation_split: float,
    normalize: bool,
    target_name: str = "target",
    scale_target: bool = False,
) -> Dataset:
    """Split into training and validation rows, then scale using training rows.

    Classification splits keep each class's share. ``y`` holds class numbers,
    or numbers to predict, in one dimension.
    """
    from sklearn.model_selection import train_test_split

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=validation_split,
        random_state=seed,
        stratify=y if class_names else None,
    )
    mean = X_train.mean(axis=0) if normalize else np.zeros(X.shape[1])
    scale = X_train.std(axis=0) if normalize else np.ones(X.shape[1])
    scale[scale == 0] = 1
    target_mean, target_scale = 0.0, 1.0
    if scale_target:
        target_mean = float(np.mean(y_train))
        target_scale = float(np.std(y_train)) or 1.0
        y_train = (y_train - target_mean) / target_scale
        y_val = (y_val - target_mean) / target_scale
    return Dataset(
        name=name,
        X_train=(X_train - mean) / scale,
        y_train=y_train.astype(np.float64)[:, None],
        X_val=(X_val - mean) / scale,
        y_val=y_val.astype(np.float64)[:, None],
        mean=mean,
        scale=scale,
        task=task,
        feature_names=feature_names,
        class_names=class_names,
        target_name=target_name,
        target_mean=target_mean,
        target_scale=target_scale,
    )
