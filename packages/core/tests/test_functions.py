import numpy as np
import pytest

from neuroscope.core.activations import ACTIVATIONS, sigmoid
from neuroscope.core.losses import LOSSES

# Zero is excluded: ReLU and leaky ReLU have no derivative there.
Z = np.array([[-5.0, -1.3, -0.2, 0.4, 1.7, 6.0]])


@pytest.mark.parametrize("name", ACTIVATIONS)
def test_derivative_matches_finite_difference(name: str) -> None:
    f = ACTIVATIONS[name]
    h = 1e-6
    numeric = (f.function(Z + h) - f.function(Z - h)) / (2 * h)
    np.testing.assert_allclose(f.derivative(Z, f.function(Z)), numeric, atol=1e-8)


def test_known_values() -> None:
    z = np.array([[-2.0, 0.0, 3.0]])
    np.testing.assert_array_equal(ACTIVATIONS["relu"].function(z), [[0, 0, 3]])
    np.testing.assert_allclose(ACTIVATIONS["leaky_relu"].function(z), [[-0.02, 0, 3]])
    np.testing.assert_allclose(
        sigmoid(np.log([[1 / 3, 1.0, 3.0]])), [[0.25, 0.5, 0.75]]
    )


def test_sigmoid_is_stable_at_extremes() -> None:
    np.testing.assert_array_equal(sigmoid(np.array([[-1e4, 1e4]])), [[0.0, 1.0]])


@pytest.mark.parametrize("name", LOSSES)
def test_loss_gradient_matches_finite_difference(name: str) -> None:
    loss = LOSSES[name]
    y = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    a = np.array([[0.8, 0.3], [0.4, 0.6], [0.2, 0.9]])
    numeric = np.zeros_like(a)
    for index in np.ndindex(a.shape):
        step = np.zeros_like(a)
        step[index] = 1e-6
        numeric[index] = (loss.value(y, a + step) - loss.value(y, a - step)) / 2e-6
    # gradient() is per sample; value() averages over samples.
    np.testing.assert_allclose(loss.gradient(y, a) / len(y), numeric, atol=1e-7)


def test_loss_known_values() -> None:
    y, a = np.array([[1.0], [0.0]]), np.array([[0.5], [0.5]])
    assert LOSSES["binary_crossentropy"].value(y, a) == pytest.approx(np.log(2))
    assert LOSSES["mse"].value(y, a) == pytest.approx(0.25)


def test_bce_is_finite_for_confidently_wrong_predictions() -> None:
    loss = LOSSES["binary_crossentropy"]
    assert np.isfinite(loss.value(np.array([[1.0]]), np.array([[0.0]])))
