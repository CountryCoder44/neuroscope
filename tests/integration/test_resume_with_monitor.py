"""Resumed training starts a new Monitor lifecycle."""

from pathlib import Path

import numpy as np

from neuroscope.contracts import Callback, EpochEnd, TrainBegin
from neuroscope.core import Dense, Network, Trainer
from neuroscope.monitor import Monitor


def test_fresh_monitor(tmp_path: Path) -> None:
    events: list[int] = []

    class Observer(Callback):
        def on_train_begin(self, event: TrainBegin) -> None:
            events.append(0)

        def on_epoch_end(self, event: EpochEnd) -> None:
            events.append(event.epoch)

    x = np.eye(3)
    model = Network(3, seed=4).add(Dense(4, "tanh")).add(Dense(3, "softmax"))
    model.compile("adam", "categorical_crossentropy")
    t = model.trainer(x, x, epochs=4)
    t.run_epoch()
    t.run_epoch()
    path = tmp_path / "run.nscheckpoint"
    t.save_checkpoint(path)
    monitor = Monitor()
    restored = Trainer.resume(path, x, x, callbacks=[monitor, Observer()])
    assert not events
    restored.run()
    assert events == [0, 3, 4]
    assert monitor.report().epoch == 4
    assert monitor.report().health
