"""Check validation metrics on the bundled and synthetic datasets."""

import numpy as np
import pytest

from neuroscope.core import Dense, Network
from neuroscope.core.datasets import (
    MULTICLASS_DATASETS,
    REGRESSION_DATASETS,
    load_dataset,
)


@pytest.mark.parametrize("name", MULTICLASS_DATASETS + REGRESSION_DATASETS)
def test_validation(name: str, seed: int = 42) -> None:
    data = load_dataset(name, seed=seed)
    model = Network(len(data.feature_names), seed=seed)
    model.add(Dense(16, "tanh"))
    if name == "spirals":
        model.add(Dense(16, "tanh"))
    if data.class_names:
        model.add(Dense(len(data.class_names), "softmax"))
        model.compile("adam", "categorical_crossentropy", learning_rate=0.01)
    else:
        model.add(Dense(1, "linear"))
        model.compile("adam", "mse", learning_rate=0.01)
    model.fit(data.X_train, data.y_train, epochs=100, batch_size=32)
    metrics = model.evaluate(data.X_val, data.y_val)
    if data.class_names:
        print(name, seed, metrics["accuracy"])
        assert metrics["accuracy"] >= 0.90
    else:
        baseline = float(np.mean((data.y_val - data.y_train.mean()) ** 2))
        print(name, seed, metrics["loss"], baseline)
        assert metrics["loss"] < baseline * 0.25
