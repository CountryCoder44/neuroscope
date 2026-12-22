import numpy as np
import pytest

from neuroscope.core import ACTIVATIONS, Dense, Network


def build(hidden: str, output: str, loss: str) -> Network:
    model = Network(3, seed=1)
    model.add(Dense(5, hidden)).add(Dense(4, hidden)).add(Dense(2, output))
    model.compile(loss=loss)
    return model


CASES = [(h, "sigmoid", "binary_crossentropy") for h in ACTIVATIONS] + [
    ("tanh", output, "mse") for output in ACTIVATIONS
]


@pytest.mark.parametrize(("hidden", "output", "loss"), CASES)
def test_parameter_gradients_match_finite_differences(
    hidden: str, output: str, loss: str
) -> None:
    model = build(hidden, output, loss)
    rng = np.random.default_rng(2)
    X = rng.normal(size=(7, 3))
    y = rng.integers(0, 2, size=(7, 2)).astype(float)
    analytic = model.gradients(X, y).parameters
    h = 1e-6
    for parameter, gradient in zip(model.parameters, analytic, strict=True):
        numeric = np.zeros_like(parameter)
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + h
            up = model.evaluate(X, y)["loss"]
            parameter[index] = original - h
            down = model.evaluate(X, y)["loss"]
            parameter[index] = original
            numeric[index] = (up - down) / (2 * h)
        np.testing.assert_allclose(gradient, numeric, rtol=1e-5, atol=1e-8)


def test_forward_and_backward_match_hand_calculation() -> None:
    # x = 2, hidden: relu(3x + 1) = 7, output: 0.5 * 7 - 1 = 2.5, target 2.
    model = Network(1).add(Dense(1, "relu")).add(Dense(1, "linear"))
    model.compile(loss="mse")
    model.weights[0][:], model.biases[0][:] = 3.0, 1.0
    model.weights[1][:], model.biases[1][:] = 0.5, -1.0
    g = model.gradients([[2.0]], [2.0])
    assert g.activations[0].item() == 7.0
    assert g.activations[1].item() == 2.5
    # dL/da = 2 * (2.5 - 2) = 1; hidden gradient = 1 * 0.5.
    assert g.weights[1].item() == pytest.approx(7.0)
    assert g.biases[1].item() == pytest.approx(1.0)
    assert g.activation_gradients[0].item() == pytest.approx(0.5)
    assert g.weights[0].item() == pytest.approx(1.0)
    assert g.biases[0].item() == pytest.approx(0.5)


def test_activation_gradients_do_not_depend_on_sample_count() -> None:
    model = build("tanh", "sigmoid", "binary_crossentropy")
    X, y = np.ones((1, 3)), np.array([[1.0, 0.0]])
    one = model.inspect(X, y).layers[0].activation_gradients
    many = model.inspect(np.repeat(X, 9, 0), np.repeat(y, 9, 0)).layers[0]
    assert one is not None and many.activation_gradients is not None
    np.testing.assert_allclose(many.activation_gradients[:1], one)
