import numpy as np
import pytest

from neuroscope.contracts import AblatableModel, InspectableModel
from neuroscope.core import SGD, Adam, Dense, Network
from neuroscope.core.optimizers import clip_by_global_norm


def network(seed: int = 0) -> Network:
    model = Network(2, seed=seed).add(Dense(4, "relu")).add(Dense(1, "sigmoid"))
    model.compile(learning_rate=0.1)
    return model


def test_satisfies_contracts() -> None:
    assert isinstance(network(), InspectableModel)
    assert isinstance(network(), AblatableModel)


def test_parameter_count_and_summary() -> None:
    model = network()
    assert model.parameter_count == (2 * 4 + 4) + (4 + 1)
    assert "Total parameters: 17" in model.summary()


def test_initialization_scales() -> None:
    rng = np.random.default_rng(0)
    he, bias = Dense(300, "relu", bias_init=-2).initialize(200, rng)
    xavier, _ = Dense(300, "tanh").initialize(200, rng)
    assert he.std() == pytest.approx(np.sqrt(2 / 200), rel=0.02)
    assert xavier.std() == pytest.approx(np.sqrt(2 / 500), rel=0.02)
    assert (bias == -2).all()


def test_seed_controls_initialization() -> None:
    np.testing.assert_array_equal(network(3).weights[0], network(3).weights[0])
    assert not np.array_equal(network(3).weights[0], network(4).weights[0])


def test_inspect_returns_copies() -> None:
    model = network()
    before = model.weights[0].copy()
    model.inspect(np.ones((3, 2))).layers[0].weights[:] = 99
    np.testing.assert_array_equal(model.weights[0], before)


def test_disabled_neuron_equals_zero_outgoing_weights() -> None:
    model, X = network(), np.random.default_rng(0).normal(size=(20, 2))
    before = [p.copy() for p in model.parameters]
    ablated = model.predict(X, disabled={0: [1, 3]})
    for old, new in zip(before, model.parameters, strict=True):
        np.testing.assert_array_equal(old, new)
    model.weights[1][[1, 3]] = 0
    np.testing.assert_allclose(ablated, model.predict(X))


@pytest.mark.parametrize("mask", [{5: [0]}, {0: [4]}, {0: [-1]}])
def test_unknown_disabled_neuron_is_rejected(mask: dict[int, list[int]]) -> None:
    with pytest.raises(IndexError):
        network().predict([[0, 0]], disabled=mask)


def test_sgd_momentum_and_adam_steps() -> None:
    p = np.array([1.0])
    SGD(0.1).step([p], [np.array([2.0])])
    assert p.item() == pytest.approx(0.8)

    p, momentum = np.array([0.0]), SGD(0.1, momentum=0.5)
    for _ in range(2):
        momentum.step([p], [np.array([1.0])])
    assert p.item() == pytest.approx(-0.1 - 0.15)

    # Bias correction makes Adam's first step the learning rate, for any scale.
    p = np.array([1.0, 1.0])
    Adam(0.01).step([p], [np.array([1e-3, -50.0])])
    np.testing.assert_allclose(p, [0.99, 1.01], rtol=1e-6)


def test_global_norm_clipping_preserves_direction() -> None:
    gradients = [np.array([3.0]), np.array([4.0])]
    assert clip_by_global_norm(gradients, 1.0) == pytest.approx(5.0)
    np.testing.assert_allclose(np.concatenate(gradients), [0.6, 0.8])


def test_input_validation() -> None:
    model = network()
    with pytest.raises(ValueError, match="shape"):
        model.predict([[1, 2, 3]])
    with pytest.raises(ValueError, match="NaN"):
        model.predict([[np.nan, 0]])
    with pytest.raises(ValueError, match="y must have shape"):
        model.evaluate([[0, 0]], [0, 1])
    with pytest.raises(ValueError, match="between 0 and 1"):
        model.evaluate([[0, 0]], [2])
    with pytest.raises(ValueError, match="sigmoid"):
        Network(1).add(Dense(1)).compile(loss="binary_crossentropy")
    with pytest.raises(ValueError, match="Unknown activation"):
        Dense(1, "nope")
    with pytest.raises(ValueError, match="at least 1"):
        Dense(0)
    with pytest.raises(RuntimeError, match="compile"):
        Network(1).add(Dense(1)).evaluate([[0]], [0])
