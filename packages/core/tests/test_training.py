import numpy as np
import pytest

from neuroscope.contracts import (
    BatchEnd,
    Callback,
    EpochEnd,
    FloatArray,
    TrainBegin,
    TrainEnd,
)
from neuroscope.core import Dense, EarlyStopping, Network

XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR_Y = np.array([0, 1, 1, 0], dtype=float)


def network(seed: int = 42, rate: float = 0.1) -> Network:
    model = Network(2, seed=seed).add(Dense(8, "tanh")).add(Dense(1, "sigmoid"))
    model.compile("adam", learning_rate=rate)
    return model


class Recorder(Callback):
    def __init__(self, stop_at: int | None = None) -> None:
        self.events: list[str] = []
        self.finite: list[bool] = []
        self.stop_at = stop_at

    def on_train_begin(self, event: TrainBegin) -> None:
        self.events.append("begin")

    def on_batch_end(self, event: BatchEnd) -> None:
        self.events.append(f"batch {event.epoch}.{event.batch}")
        self.finite.append(event.gradients_finite)

    def on_epoch_end(self, event: EpochEnd) -> None:
        self.events.append(f"epoch {event.epoch}")
        if event.epoch == self.stop_at:
            event.request_stop()

    def on_train_end(self, event: TrainEnd) -> None:
        self.events.append(f"end {event.reason}")


def test_learns_xor() -> None:
    model = network()
    model.fit(XOR_X, XOR_Y, epochs=300, batch_size=4)
    assert model.evaluate(XOR_X, XOR_Y)["accuracy"] == 1.0


def test_same_seed_reproduces_training_exactly() -> None:
    def run() -> list[FloatArray]:
        model = network()
        model.fit(XOR_X, XOR_Y, epochs=20, batch_size=2)
        return model.parameters

    for a, b in zip(run(), run(), strict=True):
        np.testing.assert_array_equal(a, b)


def test_stepping_matches_fit() -> None:
    a, b = network(), network()
    history = a.fit(XOR_X, XOR_Y, epochs=5, batch_size=2)
    trainer = b.trainer(XOR_X, XOR_Y, epochs=5, batch_size=2)
    while not trainer.finished:
        trainer.run_epoch()
    assert history.epochs == trainer.history.epochs


def test_callback_order_and_stop_request() -> None:
    recorder = Recorder(stop_at=2)
    network().fit(XOR_X, XOR_Y, epochs=9, batch_size=3, callbacks=[recorder])
    assert recorder.events == [
        "begin",
        "batch 1.1",
        "batch 1.2",
        "epoch 1",
        "batch 2.1",
        "batch 2.2",
        "epoch 2",
        "end Stopped by a callback",
    ]


def test_validation_metrics_and_early_stopping() -> None:
    history = network(rate=1e-9).fit(
        XOR_X,
        XOR_Y,
        epochs=50,
        validation_data=(XOR_X, XOR_Y),
        early_stopping=EarlyStopping(patience=3, min_delta=0.01),
    )
    assert len(history["val_loss"]) == 4
    assert history.stop_reason == "No improvement in val_loss"


def test_early_stopping_on_validation_requires_validation_data() -> None:
    with pytest.raises(ValueError, match="validation_data"):
        network().fit(XOR_X, XOR_Y, early_stopping=EarlyStopping())


def test_non_finite_gradient_is_not_applied_and_stops_training() -> None:
    model, recorder = network(), Recorder()
    model.weights[0][0, 0] = np.nan
    before = model.weights[1].copy()
    history = model.fit(XOR_X, XOR_Y, epochs=5, callbacks=[recorder])
    assert history.stop_reason == "Non-finite values in epoch 1, batch 1"
    assert recorder.finite == [False]
    np.testing.assert_array_equal(model.weights[1], before)
