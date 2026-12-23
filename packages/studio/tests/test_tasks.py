"""Every page and chart, for each kind of problem Studio can train on."""

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from neuroscope.core.datasets import load_dataset
from neuroscope.studio import theme
from neuroscope.studio.charts.heatmap import activation_heatmap
from neuroscope.studio.charts.predictions import predictions
from neuroscope.studio.config import DataConfig, LayerConfig, MonitorConfig, RunConfig
from neuroscope.studio.replay import heatmap_samples
from neuroscope.studio.session import TrainingSession
from neuroscope.studio.tasks import ALL_DATASETS, axis_label, inputs_for, output_for

PAGES = (
    "dashboard",
    "builder",
    "training",
    "playback",
    "inspector",
    "diagnostics",
    "experiments",
    "datasets",
    "settings",
)
NEW = ("iris", "blobs", "spirals", "linear", "sine")
SMALL = RunConfig(hidden=(LayerConfig(4, "tanh"),), epochs=8)


def page(name: str, run: TrainingSession) -> AppTest:
    app = AppTest.from_string(
        f"from neuroscope.studio.views import {name}\n{name}.render()",
        default_timeout=30,
    )
    app.session_state["session"] = run
    return app.run()


def session(name: str) -> TrainingSession:
    config = SMALL.with_data(DataConfig(name, samples=60))
    return TrainingSession(config, MonitorConfig())


@pytest.fixture(scope="module")
def trained() -> dict[str, TrainingSession]:
    runs = {name: session(name) for name in NEW}
    for run in runs.values():
        run.start()
        run.advance(seconds=60)
    return runs


@pytest.mark.parametrize("name", ALL_DATASETS)
def test_task_table_matches_the_datasets(name: str) -> None:
    data = load_dataset(name, samples=60)
    output = output_for(name)
    assert output.task == data.task
    assert inputs_for(name) == data.X_train.shape[1] == len(data.feature_names)
    assert output.units == max(1, len(data.class_names) if name in NEW[:3] else 1)
    assert len(data.class_names) <= len(theme.CLASS_STYLES)
    for loss in output.losses:
        RunConfig(data=DataConfig(name), loss=loss)


@pytest.mark.parametrize("name", ALL_DATASETS)
@pytest.mark.parametrize("old", ALL_DATASETS)
def test_changing_the_dataset_always_gives_a_usable_network(
    old: str, name: str
) -> None:
    config = SMALL.with_data(DataConfig(old)).with_data(DataConfig(name))
    assert RunConfig.from_json(config.to_json()) == config
    assert config.build().layers[-1].activation == output_for(name).activation


def test_changing_the_dataset_keeps_a_loss_that_still_suits() -> None:
    config = RunConfig(loss="mse")
    assert config.with_data(DataConfig("circles")).loss == "mse"
    assert config.with_data(DataConfig("sine")).loss == "mse"


def test_unsuitable_loss_is_explained() -> None:
    with pytest.raises(ValueError, match="does not suit the iris dataset"):
        RunConfig(data=DataConfig("iris"))


@pytest.mark.parametrize("view", PAGES)
@pytest.mark.parametrize("name", NEW)
def test_page_renders_before_and_after_training(
    name: str, view: str, trained: dict[str, TrainingSession]
) -> None:
    assert not page(view, session(name)).exception
    app = page(view, trained[name])
    assert not app.exception
    if name in ("linear", "sine"):
        assert not any("ccuracy" in m.label for m in app.metric)


@pytest.mark.parametrize("name", NEW)
def test_ablation_starts_from_the_network_s_own_results(
    name: str, trained: dict[str, TrainingSession]
) -> None:
    run = trained[name]
    app = page("experiments", run)
    next(b for b in app.button if b.label == "Measure all").click().run()
    assert not app.exception
    results = app.session_state["measured"][1]
    assert len(results) == 4
    for result in results:
        assert result.baseline_loss == pytest.approx(run.metrics["val_loss"])
        assert result.baseline_accuracy == run.metrics.get("val_accuracy")
    assert not app.dataframe[0].value.isna().any(axis=None)


@pytest.mark.parametrize("name", ["blobs", "spirals"])
def test_regions_show_the_most_probable_class(
    name: str, trained: dict[str, TrainingSession]
) -> None:
    run = trained[name]
    regions = predictions(run.network, run.data, steps=9).data[0]
    for i, y in enumerate(regions.y):
        for j, x in enumerate(regions.x):
            output = run.network.predict([[x, y]])[0]
            assert regions.z[i][j] == output.argmax()
            assert regions.customdata[i][j] == pytest.approx(output.max())


def test_iris_table_counts_every_validation_sample(
    trained: dict[str, TrainingSession],
) -> None:
    run = trained["iris"]
    counts = np.array(predictions(run.network, run.data).data[0].z)
    assert counts.sum() == len(run.data.y_val)
    np.testing.assert_array_equal(
        counts.sum(axis=1), np.bincount(run.data.y_val[:, 0].astype(int))
    )
    assert np.trace(counts) / counts.sum() == run.metrics["val_accuracy"]


def test_curve_shows_the_network_s_predictions(
    trained: dict[str, TrainingSession],
) -> None:
    run = trained["sine"]
    line = predictions(run.network, run.data).data[-1]
    np.testing.assert_array_equal(
        line.y, run.network.predict(np.array(line.x)[:, None])[:, 0]
    )


@pytest.mark.parametrize("name", ALL_DATASETS)
def test_failed_network_can_still_be_drawn(name: str) -> None:
    run = session(name)
    for p in run.network.parameters:
        p[...] = np.nan
    predictions(run.network, run.data)


def test_axis_says_when_values_are_scaled() -> None:
    scaled = load_dataset("iris")
    raw = load_dataset("iris", normalize=False)
    assert axis_label(raw, 0) == "sepal length (cm)"
    assert axis_label(scaled, 0) == "sepal length (cm), scaled"


def test_heatmap_of_numbers_has_ends_instead_of_classes() -> None:
    run = session("sine")
    X, targets = heatmap_samples(run)
    assert list(targets) == sorted(targets)
    layer = run.network.inspect(X).layers[0]
    figure = activation_heatmap(layer.activations, targets, layer.info, ())
    assert [a.text for a in figure.layout.annotations] == ["Low target", "High target"]
