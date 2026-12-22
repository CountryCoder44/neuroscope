import numpy as np
import pytest

from neuroscope.core.datasets import load_dataset


def test_xor_is_exact() -> None:
    data = load_dataset("xor")
    np.testing.assert_array_equal(
        data.y_train[:, 0], np.logical_xor(*data.X_train.T.astype(bool))
    )


@pytest.mark.parametrize("name", ["two_moons", "circles"])
def test_split_scaling_and_reproducibility(name: str) -> None:
    data = load_dataset(name, samples=200)
    assert (len(data.X_train), len(data.X_val)) == (150, 50)
    # Scaling is fitted on training rows, so only they are exactly standardized.
    np.testing.assert_allclose(data.X_train.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(data.X_train.std(axis=0), 1)
    assert not np.allclose(data.X_val.mean(axis=0), 0, atol=1e-6)
    np.testing.assert_array_equal(data.X_val, load_dataset(name, samples=200).X_val)


def test_invalid_options() -> None:
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_dataset("nope")
    with pytest.raises(ValueError, match="validation_split"):
        load_dataset("circles", validation_split=1)
