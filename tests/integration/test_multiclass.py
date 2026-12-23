"""Train a multiclass network with the real Monitor callback."""

import numpy as np

from neuroscope.contracts import NeuronRef
from neuroscope.core import LOSSES, Dense, Network
from neuroscope.monitor import Monitor
from neuroscope.monitor.ablation import AblationStudy


def test_monitor_softmax() -> None:
    x = np.eye(3)
    model = Network(3, seed=4).add(Dense(5, "tanh")).add(Dense(3, "softmax"))
    model.compile("adam", "categorical_crossentropy")
    monitor = Monitor()
    history = model.fit(x, [0, 1, 2], epochs=3, callbacks=[monitor])
    assert np.isfinite(history["loss"]).all()
    assert monitor.report().health
    np.testing.assert_allclose(model.predict(x).sum(axis=1), 1)


def test_ablation_scores_match_the_network() -> None:
    x, y = np.eye(3), np.eye(3)
    model = Network(3, seed=4).add(Dense(5, "tanh")).add(Dense(3, "softmax"))
    model.compile("adam", "categorical_crossentropy", learning_rate=0.05)
    model.fit(x, y, epochs=30)
    loss = LOSSES["categorical_crossentropy"].value
    study = AblationStudy(model, x, y, loss=loss, task="multiclass")
    result = study.ablate(NeuronRef(0, 0))
    expected = model.evaluate(x, y)
    np.testing.assert_allclose(result.baseline_loss, expected["loss"])
    assert result.baseline_accuracy == expected["accuracy"]
    assert result.loss_delta != 0
