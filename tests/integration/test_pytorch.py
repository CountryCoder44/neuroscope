"""Compare the two model implementations on identical parameters."""

from collections.abc import Callable
from dataclasses import fields

import numpy as np
import pytest

from neuroscope.core import Dense, Network

torch = pytest.importorskip("torch")
from torch import Tensor, nn  # noqa: E402

from neuroscope.monitor.pytorch import PyTorchAdapter  # noqa: E402


def categorical(output: Tensor, target: Tensor) -> Tensor:
    return -(target * output.log()).sum(dim=1).mean()


@pytest.mark.parametrize(
    ("names", "name", "loss"),
    [
        (["linear"], "mse", nn.MSELoss()),
        (["tanh", "relu", "linear"], "mse", nn.MSELoss()),
        (["linear", "sigmoid"], "binary_crossentropy", nn.BCELoss()),
        (["relu", "softmax"], "categorical_crossentropy", categorical),
    ],
)
def test_core_parity(
    names: list[str], name: str, loss: Callable[[Tensor, Tensor], Tensor]
) -> None:
    rng = np.random.default_rng(17)
    X = rng.normal(size=(9, 2))
    y = np.eye(3)[rng.integers(3, size=len(X))]
    core = Network(2, seed=11)
    model = nn.Sequential()
    for activation in names:
        core.add(Dense(3, activation))
        w = core.weights[-1]
        layer = nn.Linear(*w.shape, dtype=torch.float64)
        core.biases[-1][:] = rng.normal(scale=0.1, size=3)
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(w.T))
            layer.bias.copy_(torch.from_numpy(core.biases[-1]))
        model.append(layer)
        if activation != "linear":
            model.append(
                {
                    "relu": nn.ReLU(),
                    "sigmoid": nn.Sigmoid(),
                    "tanh": nn.Tanh(),
                    "softmax": nn.Softmax(dim=1),
                }[activation]
            )
    core.compile(loss=name)
    adapter = PyTorchAdapter(model, loss)
    for targets in (None, y):
        expected = core.inspect(X, targets)
        actual = adapter.inspect(X, targets)
        assert actual.loss == pytest.approx(expected.loss, abs=1e-12)
        for a, b in zip(actual.layers, expected.layers, strict=True):
            assert a.info == b.info
            for field in fields(b):
                if field.name == "info":
                    continue
                left, right = getattr(a, field.name), getattr(b, field.name)
                if right is None:
                    assert left is None
                else:
                    assert left.dtype == np.float64
                    np.testing.assert_allclose(left, right, atol=1e-12, rtol=1e-11)
