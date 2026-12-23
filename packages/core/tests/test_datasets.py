import numpy as np
import pytest

from neuroscope.core.datasets import (
    DATASETS,
    MULTICLASS_DATASETS,
    REGRESSION_DATASETS,
    load_dataset,
)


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


ALL = DATASETS + MULTICLASS_DATASETS + REGRESSION_DATASETS


def test_menu_and_error() -> None:
    assert DATASETS == ("xor", "two_moons", "circles")
    assert MULTICLASS_DATASETS == ("iris", "blobs", "spirals")
    assert REGRESSION_DATASETS == ("linear", "sine")
    with pytest.raises(ValueError) as error:
        load_dataset("unknown")
    assert all(name in str(error.value) for name in ALL)


@pytest.mark.parametrize("name", ALL)
def test_all_datasets(name: str) -> None:
    data = load_dataset(name, samples=101)
    repeat = load_dataset(name, samples=101)
    other = load_dataset(name, samples=101, seed=1)
    task, classes = (
        ("binary", 2)
        if name in DATASETS
        else (("multiclass", 3) if name in MULTICLASS_DATASETS else ("regression", 0))
    )
    assert data.task == task
    width = {"sine": 1, "iris": 4}.get(name, 2)
    assert len(set(data.feature_names)) == width
    assert len(set(data.class_names)) == classes
    assert all(data.feature_names + data.class_names)
    assert data.mean.shape == data.scale.shape == (width,)
    assert np.array_equal(data.X_train, other.X_train) == (name == "xor")
    for key in ("X_train", "X_val", "y_train", "y_val", "mean", "scale"):
        a = getattr(data, key)
        assert np.isfinite(a).all() and a.dtype == np.float64
        np.testing.assert_array_equal(a, getattr(repeat, key))
    train, val = {"xor": (4, 4), "iris": (112, 38)}.get(name, (75, 26))
    for x, y, n in [(data.X_train, data.y_train, train), (data.X_val, data.y_val, val)]:
        assert x.shape == (n, width) and y.shape == (n, 1)
        if classes:
            labels, counts = np.unique(y, return_counts=True)
            np.testing.assert_array_equal(labels, np.arange(classes))
            assert np.ptp(counts) <= 1
    if classes:
        assert (
            np.ptp(
                np.unique(
                    np.concatenate([data.y_train, data.y_val]), return_counts=True
                )[1]
            )
            <= 1
        )


@pytest.mark.parametrize("name", ALL[1:])
def test_scaling_and_raw(name: str) -> None:
    raw = load_dataset(name, normalize=False, noise=0)
    data = load_dataset(name, noise=0)
    np.testing.assert_array_equal(raw.mean, 0)
    np.testing.assert_array_equal(raw.scale, 1)
    np.testing.assert_array_equal(data.mean, raw.X_train.mean(axis=0))
    np.testing.assert_array_equal(data.scale, raw.X_train.std(axis=0))
    for part in ("train", "val"):
        x = getattr(raw, "X_" + part)
        y = getattr(raw, "y_" + part)
        np.testing.assert_array_equal(
            getattr(data, "X_" + part), (x - data.mean) / data.scale
        )
        np.testing.assert_array_equal(getattr(data, "y_" + part), y)
        if name == "linear":
            np.testing.assert_array_equal(y[:, 0], 2 * x[:, 0] - x[:, 1] + 0.5)
        if name == "sine":
            np.testing.assert_array_equal(y[:, 0], np.sin(x[:, 0]))


def test_iris_raw_and_ignored_options() -> None:
    from sklearn.datasets import load_iris

    iris = load_iris()
    data = load_dataset("iris", normalize=False, samples=1, noise=-1)
    assert data.class_names == ("setosa", "versicolor", "virginica")
    assert data.feature_names == tuple(iris.feature_names)
    x = np.vstack([data.X_train, data.X_val])
    y = np.vstack([data.y_train, data.y_val])
    assert sorted(np.column_stack([x, y]).tolist()) == sorted(
        np.column_stack([iris.data, iris.target]).tolist()
    )


@pytest.mark.parametrize("name", ALL[1:])
@pytest.mark.parametrize("split", [0.001, 0.999])
def test_tiny_splits(name: str, split: float) -> None:
    if name in REGRESSION_DATASETS and split < 0.5:
        assert len(load_dataset(name, validation_split=split).y_val) == 1
    else:
        with pytest.raises(ValueError, match="validation_split"):
            load_dataset(name, validation_split=split)


@pytest.mark.parametrize(
    "key,value",
    [
        ("samples", 9),
        ("samples", 10.5),
        ("noise", -1),
        ("noise", np.nan),
        ("noise", np.inf),
        ("validation_split", 0),
        ("seed", -1),
    ],
)
def test_bad_options(key: str, value: float) -> None:
    with pytest.raises(ValueError, match=key):
        load_dataset("blobs", **{key: value})


# First standardized rows recorded before extending the binary loader.
@pytest.mark.parametrize(
    "name,train,val",
    [
        ("xor", [0.0, 0.0], [0.0, 0.0]),
        (
            "two_moons",
            [-1.354019463256865, 0.758631421728342],
            [0.7455546019747522, 0.1849938611577679],
        ),
        (
            "circles",
            [-0.3488539423612963, -1.7324273708868985],
            [1.9860172458018068, 0.5744278576187966],
        ),
    ],
)
def test_original_rows(name: str, train: list[float], val: list[float]) -> None:
    data = load_dataset(name, samples=101, seed=17)
    np.testing.assert_allclose(data.X_train[0], train, rtol=1e-13)
    np.testing.assert_allclose(data.X_val[0], val, rtol=1e-13)
