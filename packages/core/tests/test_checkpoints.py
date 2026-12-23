"""Exact restart and training lifecycle tests."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from neuroscope.contracts import BatchEnd, Callback
from neuroscope.core import SGD, Dense, EarlyStopping, ModelFileError, Network, Trainer
from neuroscope.core.checkpoints import read_metadata

X = np.random.default_rng(71).normal(size=(19, 2))
Y = np.arange(19) % 3
VAL = (X[:5], Y[:5])


def _trainer(opt: str = "adam", epochs: int = 7, validation: bool = True) -> Trainer:
    model = Network(2, seed=8).add(Dense(5, "tanh")).add(Dense(3, "softmax"))
    model.compile(opt, "categorical_crossentropy", learning_rate=0.04)
    return model.trainer(
        X,
        Y,
        epochs=epochs,
        batch_size=6,
        clip_norm=0.15,
        validation_data=VAL if validation else None,
        early_stopping=EarlyStopping(20, 0.001, "loss"),
    )


def _equal(a: Trainer, b: Trainer) -> None:
    assert a.history == b.history
    assert a._rng.bit_generator.state == b._rng.bit_generator.state
    assert a._early_stopping == b._early_stopping
    assert a._clip_norm == b._clip_norm
    for x, y in zip(a.network.parameters, b.network.parameters, strict=True):
        assert x.tobytes() == y.tobytes()
    for k, value in vars(a.network.optimizer).items():
        other = getattr(b.network.optimizer, k)
        if isinstance(value, list):
            assert [v.tobytes() for v in value] == [v.tobytes() for v in other]
        else:
            assert value == other


@pytest.mark.parametrize("optimizer", ["sgd", "momentum", "adam"])
@pytest.mark.parametrize("pause", [0, 1, 4, 7])
def test_exact(tmp_path: Path, optimizer: str, pause: int) -> None:
    path = tmp_path / "run.nscheckpoint"
    baseline = _trainer(optimizer)
    baseline.run()
    trainer = _trainer(optimizer)
    for _ in range(pause):
        trainer.run_epoch()
    trainer.save_checkpoint(path)
    loaded = Trainer.resume(path, X, np.eye(3)[Y], validation_data=VAL)
    _equal(trainer, loaded)
    trainer.run()
    loaded.run()
    _equal(baseline, trainer)
    _equal(baseline, loaded)


def test_two_restarts_including_subprocess(tmp_path: Path) -> None:
    path = tmp_path / "run"
    t = _trainer(validation=False)
    t.run_epoch()
    t.save_checkpoint(path)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import numpy as np
import sys
from neuroscope.core import Trainer
x=np.random.default_rng(71).normal(size=(19,2))
t=Trainer.resume(sys.argv[1],x,np.arange(19)%3)
t.run_epoch()
t.save_checkpoint(sys.argv[1])
""",
            str(path),
        ],
        check=True,
    )
    loaded = Trainer.resume(path, X, Y)
    assert loaded.epoch == 2
    loaded.run()
    t.run()
    _equal(t, loaded)


def test_totals(tmp_path: Path) -> None:
    path = tmp_path / "run"
    t = _trainer(epochs=3, validation=False)
    t.run_epoch()
    t.save_checkpoint(path)
    assert Trainer.resume(path, X, Y, epochs=1).finished
    assert len(Trainer.resume(path, X, Y, epochs=2).run().epochs) == 2
    t.run()
    t.save_checkpoint(path)
    for total in [0, 2, -1, True, 3.5]:
        with pytest.raises(ValueError, match="epochs"):
            Trainer.resume(path, X, Y, epochs=total)
    assert Trainer.resume(path, X, Y, epochs=3).finished
    extended = Trainer.resume(path, X, Y, epochs=7)
    extended.run()
    baseline = _trainer(validation=False)
    baseline.run()
    _equal(extended, baseline)


def test_early_stop_and_manual_stop(tmp_path: Path) -> None:
    path = tmp_path / "early"
    t = _trainer()
    t._early_stopping = EarlyStopping(2, 100, "val_loss")
    t.run_epoch()
    t.run_epoch()
    t.save_checkpoint(path)
    restored = Trainer.resume(path, X, Y, validation_data=VAL)
    assert restored.run() == t.run()
    assert t.epoch == 3
    assert t.history.stop_reason == "No improvement in val_loss"
    manual = _trainer()
    manual.stop()
    for stopped in (manual, t):
        stopped.save_checkpoint(path)
        assert (
            Trainer.resume(path, X, Y, validation_data=VAL, epochs=10).run()
            == stopped.history
        )


def test_different_data(tmp_path: Path) -> None:
    t = _trainer()
    path = tmp_path / "run"
    t.save_checkpoint(path)
    for x, y in [(X[::-1], Y), (X, Y[::-1] + 1), (X[1:], Y[1:]), (X, (Y + 1) % 3)]:
        with pytest.raises(ValueError, match="training data"):
            Trainer.resume(path, x, y, validation_data=VAL)
    for val in [None, (X, Y), (X[:5] + 1, Y[:5])]:
        with pytest.raises(ValueError, match="validation data"):
            Trainer.resume(path, X, Y, validation_data=val)
    _trainer(validation=False).save_checkpoint(path)
    with pytest.raises(ValueError, match="validation data"):
        Trainer.resume(path, X, Y, validation_data=VAL)


def test_mid_epoch(tmp_path: Path) -> None:
    class Save(Callback):
        def on_batch_end(self, event: BatchEnd) -> None:
            with pytest.raises(RuntimeError, match="between epochs"):
                t.save_checkpoint(tmp_path / "mid")

    t = _trainer(epochs=1)
    t._callbacks = [Save()]
    t.run()


def test_custom(tmp_path: Path) -> None:
    class Custom(SGD):
        pass

    t = _trainer()
    t.network.compile(Custom(), "categorical_crossentropy")
    with pytest.raises(ModelFileError, match="SGD and Adam"):
        t.save_checkpoint(tmp_path / "bad")


def test_momentum_example() -> None:
    def run(order: list[float], reset: bool = False) -> float:
        opt = SGD(0.1, 0.5)
        w = np.array([1.0])
        for i, target in enumerate(order):
            if i and reset:
                opt = SGD(0.1, 0.5)
            opt.step([w], [w - target])
        return float(w[0])

    assert run([0, 2]) == pytest.approx(0.96)
    assert run([0, 2], True) == pytest.approx(1.01)
    assert run([2, 0]) == pytest.approx(1.04)


def test_metadata_is_kept_and_validated(tmp_path: Path) -> None:
    model = Network(2, seed=0).add(Dense(1, "sigmoid"))
    model.compile("adam", "binary_crossentropy")
    X, y = np.eye(2), np.array([0.0, 1.0])
    trainer = model.trainer(X, y, epochs=3)
    trainer.run_epoch()
    path = tmp_path / "run.nscheckpoint"
    trainer.save_checkpoint(path, {"note": [1, None, "é"]})
    assert read_metadata(path) == {"note": [1, None, "é"]}
    assert Trainer.resume(path, X, y).epoch == 1
    with pytest.raises(ModelFileError):
        trainer.save_checkpoint(path, {"note": object()})


def test_callbacks_can_be_added_only_before_training() -> None:
    model = Network(2, seed=0).add(Dense(1, "sigmoid"))
    model.compile("sgd", "binary_crossentropy")
    trainer = model.trainer(np.eye(2), np.array([0.0, 1.0]), epochs=3)
    trainer.add_callback(Callback())
    trainer.run_epoch()
    with pytest.raises(RuntimeError, match="before training"):
        trainer.add_callback(Callback())
