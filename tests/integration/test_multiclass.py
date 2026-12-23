"""Train a multiclass network with the real Monitor callback."""

import numpy as np

from neuroscope.core import Dense, Network
from neuroscope.monitor import Monitor


def test_monitor_softmax() -> None:
    x = np.eye(3)
    model = Network(3, seed=4).add(Dense(5, "tanh")).add(Dense(3, "softmax"))
    model.compile("adam", "categorical_crossentropy")
    monitor = Monitor()
    history = model.fit(x, [0, 1, 2], epochs=3, callbacks=[monitor])
    assert np.isfinite(history["loss"]).all()
    assert monitor.report().health
    np.testing.assert_allclose(model.predict(x).sum(axis=1), 1)
