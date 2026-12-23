"""Optional dense PyTorch adapter."""

import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from neuroscope.contracts import AblatableModel, EpochEnd, NeuronRef, TrainBegin
from neuroscope.monitor import Monitor
from neuroscope.monitor.ablation import AblationStudy

torch = pytest.importorskip("torch")
from torch import Tensor, nn  # noqa: E402

from neuroscope.monitor.pytorch import PyTorchAdapter  # noqa: E402

X = np.linspace(-1, 1, 32)[:, None]
Y = X**2


@pytest.fixture
def model() -> nn.Sequential:
    net = nn.Sequential(nn.Linear(1, 2), nn.Tanh(), nn.Linear(2, 1)).double()
    rng = np.random.default_rng(23)
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.from_numpy(rng.normal(size=tuple(p.shape))))
    return net


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("training", [False, True])
def test_state(model: nn.Sequential, fail: bool, training: bool) -> None:
    model.train(training)
    model[0].train(not training)
    model[0].weight.requires_grad_(False)
    model[2].bias.grad = torch.ones_like(model[2].bias)
    spy = Mock(return_value=None)
    model[0].register_forward_hook(spy)
    model[2].weight.register_hook(spy)
    hooks = [model[0]._forward_hooks, model[2].weight._backward_hooks]
    before = [h.copy() for h in hooks]
    modes = [m.training for m in model.modules()]
    params = [(p, p.clone(), p.requires_grad, p.grad) for p in model.parameters()]
    rng = torch.get_rng_state()

    def loss(a: Tensor, b: Tensor) -> Tensor:
        torch.rand(1)
        if fail:
            raise RuntimeError("intentional")
        return (a - b).square().mean()

    adapter = PyTorchAdapter(model, loss)
    assert isinstance(adapter, AblatableModel)
    with torch.no_grad():
        adapter.predict(X, disabled={0: [0]})
        if fail:
            with pytest.raises(RuntimeError, match="intentional"):
                adapter.inspect(X, Y)
        else:
            layer = adapter.inspect(X, Y).layers[0]
            assert layer.weight_gradients is not None
            for array in (layer.weights, layer.biases, layer.outgoing_weights):
                array.fill(99)
        assert not torch.is_grad_enabled()
    assert torch.equal(rng, torch.get_rng_state())
    assert modes == [m.training for m in model.modules()]
    assert hooks == before
    spy.assert_not_called()
    for p, value, requires, grad in params:
        assert torch.equal(p, value) and p.requires_grad == requires
        assert p.grad is grad
        if grad is not None:
            assert torch.all(grad == 1)


def test_inference_mode(model: nn.Sequential) -> None:
    adapter = PyTorchAdapter(model, nn.MSELoss())
    expected = adapter.inspect(X, Y).layers[0].weight_gradients
    with torch.inference_mode():
        actual = adapter.inspect(X, Y).layers[0].weight_gradients
        assert torch.is_inference_mode_enabled()
    np.testing.assert_array_equal(actual, expected)


def test_differences(model: nn.Sequential) -> None:
    adapter = PyTorchAdapter(model, nn.MSELoss())
    layers = adapter.inspect(X, Y).layers
    h = 1e-6
    with torch.no_grad():
        for i, layer in enumerate(layers):
            module = model[2 * i]
            for p, g in [
                (module.weight, layer.weight_gradients.T),
                (module.bias, layer.bias_gradients),
            ]:
                for idx in np.ndindex(tuple(p.shape)):
                    old = p[idx].item()
                    p[idx] = old + h
                    plus = np.mean((adapter.predict(X) - Y) ** 2)
                    p[idx] = old - h
                    minus = np.mean((adapter.predict(X) - Y) ** 2)
                    p[idx] = old
                    assert g[idx] == pytest.approx((plus - minus) / (2 * h), abs=1e-8)
        a = torch.from_numpy(layers[0].activations)
        for j in range(2):
            delta = torch.zeros_like(a)
            delta[:, j] = h
            plus = (model[2](a + delta).numpy() - Y) ** 2
            minus = (model[2](a - delta).numpy() - Y) ** 2
            np.testing.assert_allclose(
                layers[0].activation_gradients[:, j],
                ((plus - minus) / (2 * h)).ravel(),
                atol=1e-8,
            )


def test_ablation(model: nn.Sequential) -> None:
    adapter = PyTorchAdapter(model, nn.MSELoss())
    with torch.no_grad():
        hidden = model[:2](torch.from_numpy(X))
        hidden[:, 1] = 0
        expected = model[2](hidden).numpy()
    np.testing.assert_allclose(adapter.predict(X, disabled={0: [1]}), expected)
    study = AblationStudy(
        adapter, X, Y, task="regression", loss=lambda y, p: float(np.mean((y - p) ** 2))
    )
    assert study.ablate(NeuronRef(0, 1)).ablated_loss == pytest.approx(
        np.mean((expected - Y) ** 2)
    )
    assert not adapter.predict(X, disabled={1: [0]}).any()
    for mask in ({-1: []}, {2: [0]}, {0: [-1]}, {0: [2]}):
        with pytest.raises(IndexError):
            adapter.predict(X, disabled=mask)


@pytest.mark.parametrize("dead", [False, True])
def test_monitor(model: nn.Sequential, dead: bool) -> None:
    model[1] = nn.ReLU()
    with torch.no_grad():
        model[0].weight.fill_(1)
        model[0].bias.zero_()
        if dead:
            model[0].bias[0] = -2
    adapter = PyTorchAdapter(model.float(), nn.MSELoss())
    monitor = Monitor()
    monitor.on_train_begin(TrainBegin(adapter, X, Y, 5, 32))
    for epoch in range(1, 6):
        monitor.on_epoch_end(EpochEnd(adapter, epoch, {}, 0.1, lambda: None))
    found = [
        a.neuron for a in monitor.report().anomalies if a.detector == "dead_neuron"
    ]
    assert found == ([0] if dead else [])


def test_logits(model: nn.Sequential) -> None:
    model = model.float()
    adapter = PyTorchAdapter(model, nn.BCEWithLogitsLoss())
    obs = adapter.inspect(X, Y)
    assert obs.layers[-1].info.activation == "linear"
    assert obs.outputs.dtype == np.float64
    np.testing.assert_allclose(
        obs.layers[-1].activation_gradients,
        1 / (1 + np.exp(-obs.outputs)) - Y,
        atol=1e-6,
    )
    ce = PyTorchAdapter(model[:1], nn.CrossEntropyLoss())
    labels = (X > 0).astype(float)
    outputs = model[0](torch.tensor(X, dtype=torch.float32))
    expected = nn.CrossEntropyLoss()(
        outputs, torch.tensor(labels.ravel(), dtype=torch.long)
    )
    for y in (labels, labels.ravel()):
        assert ce.inspect(X, y).loss == pytest.approx(expected.item())
    with pytest.raises(ValueError, match="class numbers"):
        ce.inspect(X, Y)


def test_unsupported(model: nn.Sequential) -> None:
    for bad in (
        nn.Conv1d(1, 1, 1),
        nn.Dropout(),
        nn.BatchNorm1d(2),
        nn.Sequential(nn.ReLU()),
        nn.Linear(2, 1, bias=False),
        model[0],
        nn.Softmax(dim=0),
    ):
        with pytest.raises(ValueError, match="Layer 1"):
            PyTorchAdapter(nn.Sequential(model[0], bad), nn.MSELoss())
    with pytest.raises(ValueError, match="Layer 1"):
        PyTorchAdapter(
            nn.Sequential(model[0], nn.Softmax(dim=1), model[2]), nn.MSELoss()
        )


def test_optional_import() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules['torch'] = None
import neuroscope.monitor
try:
    import neuroscope.monitor.pytorch
except ImportError as exc:
    assert 'neuroscope-monitor[pytorch]' in str(exc)
else:
    raise AssertionError
""",
        ],
        check=True,
    )
