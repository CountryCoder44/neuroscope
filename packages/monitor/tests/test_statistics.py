import numpy as np
from monitor_fakes import observation

from neuroscope.monitor.statistics import compute_statistics


def test_activation_statistics_by_hand() -> None:
    s = compute_statistics(observation(np.array([[0.0, -1], [0, 1], [2, 3], [4, 5]])))
    np.testing.assert_allclose(s.activation_mean, [1.5, 2])
    np.testing.assert_allclose(s.activation_median, [1, 2])
    np.testing.assert_allclose(s.activation_variance, [2.75, 5])
    np.testing.assert_allclose(s.zero_fraction, [0.5, 0])
    np.testing.assert_allclose(s.positive_fraction, [0.5, 0.75])
    np.testing.assert_allclose(s.negative_fraction, [0, 0.25])
    assert np.isnan(s.saturation_fraction).all()


def test_saturation_uses_each_functions_own_limits() -> None:
    a = np.array([[0.01], [0.5], [0.99], [0.0]])
    sigmoid = compute_statistics(observation(a, "sigmoid"))
    tanh = compute_statistics(observation(a, "tanh"))
    assert sigmoid.saturation_fraction.item() == 0.75
    assert tanh.saturation_fraction.item() == 0.25


def test_weight_statistics_and_change() -> None:
    a = np.ones((3, 2))
    old = observation(a, weights=np.zeros((2, 2)))
    new = observation(
        a,
        weights=np.array([[3.0, 0], [4, -1]]),
        outgoing=np.array([[1.0, 0], [6, 8]]),
    )
    s = compute_statistics(new, old)
    np.testing.assert_allclose(s.incoming_weight_norm, [5, 1])
    np.testing.assert_allclose(s.outgoing_weight_norm, [1, 10])
    np.testing.assert_allclose(s.max_abs_weight, [4, 1])
    np.testing.assert_allclose(s.weight_change, [5, 1])


def test_gradient_statistics_include_the_bias() -> None:
    s = compute_statistics(observation(np.ones((3, 1))))
    np.testing.assert_allclose(s.parameter_gradient_norm, [np.sqrt(3)])
    np.testing.assert_allclose(s.activation_gradient_mean_abs, [1])
