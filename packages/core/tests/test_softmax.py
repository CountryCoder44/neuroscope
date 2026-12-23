from pathlib import Path

import numpy as np
import pytest
from numpy.typing import ArrayLike
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

from neuroscope.contracts import FloatArray
from neuroscope.core import ACTIVATIONS, LOSSES, Dense, Network
from neuroscope.core.activations import get_activation, softmax

CCE = "categorical_crossentropy"
X = np.array([[1.0, 2.0], [-0.7, 0.4], [0.3, -0.2]])
Y = np.array([2, 1, 0])


def _model(depth: int = 1) -> Network:
    model = Network(2, seed=21)
    for _ in range(depth):
        model.add(Dense(4, "tanh"))
    model.add(Dense(3, "softmax"))
    model.compile("adam", CCE)
    return model


@pytest.mark.parametrize(("depth", "extreme"), [(1, False), (2, False), (1, True)])
def test_every_parameter(depth: int, extreme: bool) -> None:
    model = _model(depth)
    if extreme:
        model.biases[-1][:] = [1000, 0, -1000]
    h = 1e-5
    for p, g in zip(model.parameters, model.gradients(X, Y).parameters, strict=True):
        for index in np.ndindex(p.shape):
            original = p[index]
            p[index] = original + h
            plus = model.evaluate(X, Y)["loss"]
            p[index] = original - h
            minus = model.evaluate(X, Y)["loss"]
            p[index] = original
            assert g[index] == pytest.approx((plus - minus) / (2 * h), abs=5e-8)


def test_worked_example() -> None:
    model = Network(1, seed=1).add(Dense(3, "softmax", "zeros"))
    model.compile(loss=CCE)
    model.weights[0][0, 0] = np.log(2)
    x = np.array([[1.0], [0.0]])
    y = np.array([1, 0])
    g = model.gradients(x, y)
    np.testing.assert_allclose(g.activations[0], [[0.5, 0.25, 0.25], [1 / 3] * 3])
    assert g.loss == pytest.approx(np.log(12) / 2)
    np.testing.assert_allclose(g.activation_gradients[0], [[0, -4, 0], [-3, 0, 0]])
    np.testing.assert_allclose(g.weights[0], [[0.25, -0.375, 0.125]])
    np.testing.assert_allclose(g.biases[0], [-1 / 12, -5 / 24, 7 / 24])
    assert model.evaluate(x, y)["accuracy"] == 0.5


def test_targets_inspection_and_files(tmp_path: Path) -> None:
    model = _model()
    reference = model.gradients(X, Y)
    for y in (Y[:, None], np.eye(3)[Y]):
        assert model.evaluate(X, Y) == model.evaluate(X, y)
        for a, b in zip(
            reference.parameters, model.gradients(X, y).parameters, strict=True
        ):
            np.testing.assert_array_equal(a, b)
    obs = model.inspect(X, Y)
    np.testing.assert_array_equal(obs.outputs, model.predict(X))
    for i, layer in enumerate(obs.layers):
        np.testing.assert_allclose(
            layer.activation_gradients[0],
            model.inspect(X[:1], Y[:1]).layers[i].activation_gradients[0],
        )
    masked = model.predict(X, disabled={0: [0]})
    np.testing.assert_allclose(masked.sum(axis=1), 1)
    assert not np.array_equal(masked, obs.outputs)
    model.fit(X, Y)
    path = tmp_path / "softmax.nscope"
    model.save(path)
    restored = Network.load(path)
    assert restored.loss.name == CCE
    assert restored.predict(X).tobytes() == model.predict(X).tobytes()
    for a, b in zip(model.parameters, restored.parameters, strict=True):
        assert a.tobytes() == b.tobytes()


def test_extremes_and_shift() -> None:
    assert "softmax" not in ACTIVATIONS
    z = np.array([[1.0, 2.0, 3.0], [-2.0, 1.0, 4.0]])
    with np.errstate(over="raise"):
        shifted = get_activation("softmax").function(z + np.array([[1000], [-1000]]))
    np.testing.assert_allclose(shifted, softmax(z))
    model = _model(0)
    model.weights[0].fill(0)
    model.biases[0][:] = [1000, 0, -1000]
    g = model.gradients(X[:1], [2])
    assert model.evaluate(X[:1], [2])["loss"] == g.loss == 2000
    np.testing.assert_array_equal(g.biases[0], [1, 0, -1])
    assert np.isfinite(model.loss.value(np.eye(3)[[2]], g.activations[0]))
    model.biases[0][0] = np.nan
    assert np.isnan(model.evaluate(X, Y)["loss"])
    assert not model.gradients(X, Y).finite


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_categorical_requires_softmax(activation: str) -> None:
    with pytest.raises(ValueError, match="softmax"):
        Network(2).add(Dense(3, activation)).compile(loss=CCE)


@pytest.mark.parametrize("loss", LOSSES)
def test_forbidden_softmax(loss: str) -> None:
    with pytest.raises(ValueError, match="output"):
        Network(2).add(Dense(2, "softmax")).add(Dense(2, "softmax")).compile(loss=loss)
    with pytest.raises(ValueError, match="2 units"):
        Network(2).add(Dense(1, "softmax")).compile(loss=loss)
    if loss != CCE:
        with pytest.raises(ValueError, match=CCE):
            Network(2).add(Dense(3, "softmax")).compile(loss=loss)


@pytest.mark.parametrize(
    "bad",
    [
        [1, 0, -1],
        [3, 0, 0],
        [0.1, 0, 1],
        [np.nan, 0, 1],
        [0, 1],
        np.ones((3, 2)),
        np.zeros((3, 3)),
        np.ones((3, 3)),
        [[0.5, 0, 0.5]] * 3,
        [[2, -1, 0]] * 3,
    ],
)
def test_bad_targets(bad: ArrayLike) -> None:
    with pytest.raises(ValueError, match=r"Class|shape|One-hot|NaN"):
        _model().evaluate(X, bad)


@pytest.mark.parametrize("y", [Y.astype(float), Y[:, None].astype(float)])
def test_loss_function_rejects_class_numbers(y: FloatArray) -> None:
    with pytest.raises(ValueError, match="one-hot"):
        LOSSES[CCE].value(y, _model().predict(X))


def test_iris() -> None:
    x, y = load_iris(return_X_y=True)
    rng = np.random.default_rng(42)
    indices = np.stack([rng.permutation(np.flatnonzero(y == k)) for k in range(3)])
    train, val = indices[:, 10:].ravel(), indices[:, :10].ravel()
    scaler = StandardScaler().fit(x[train])
    model = Network(4, seed=42).add(Dense(12, "tanh")).add(Dense(3, "softmax"))
    model.compile("adam", CCE, learning_rate=0.01)
    validation = (scaler.transform(x[val]), y[val])
    history = model.fit(
        scaler.transform(x[train]),
        y[train],
        epochs=100,
        batch_size=16,
        validation_data=validation,
    )
    accuracy = model.evaluate(*validation)["accuracy"]
    print(f"Iris validation accuracy: {accuracy:.6%}")
    assert history["val_accuracy"][-1] == accuracy >= 0.9
