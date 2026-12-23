"""Training on the user's own CSV file, from reading it to saving a model."""

import json
from dataclasses import replace

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from neuroscope.core.tables import Table, read_csv
from neuroscope.studio import model_files
from neuroscope.studio.charts.predictions import predictions
from neuroscope.studio.config import (
    DataConfig,
    LayerConfig,
    MonitorConfig,
    RunConfig,
    TableConfig,
)
from neuroscope.studio.session import TrainingSession

PAGES = (
    "dashboard",
    "builder",
    "training",
    "playback",
    "inspector",
    "diagnostics",
    "experiments",
    "datasets",
)
SMALL = RunConfig(hidden=(LayerConfig(4, "tanh"),), epochs=6)
KINDS = {
    "two classes": (("size", "weight", "age"), "sold"),
    "two features": (("size", "weight"), "sold"),
    "one feature": (("size",), "sold"),
    "five classes": (("size", "weight"), "grade"),
    "a number": (("size", "weight", "age"), "price"),
    "a number from two": (("size", "weight"), "price"),
    "a number from one": (("size",), "price"),
}


def table(seed: int = 0) -> Table:
    rng = np.random.default_rng(seed)
    lines = ["size,weight,age,color,sold,grade,price"]
    for i in range(100):
        a, b, c = rng.normal(size=3)
        color = "red" if a > 0 else "blue"
        sold = "yes" if a + b > 0 else "no"
        price = 1000 + 200 * a + c
        lines.append(f"{a},{b},{c},{color},{sold},grade {i % 5},{price}")
    return read_csv("\n".join(lines).encode(), "shop.csv")


def source(kind: str) -> TableConfig:
    features, target = KINDS[kind]
    return TableConfig(table(), features, target, predict_number=target == "price")


def page(name: str, run: TrainingSession) -> AppTest:
    app = AppTest.from_string(
        f"from neuroscope.studio.views import {name}\n{name}.render()",
        default_timeout=30,
    )
    app.session_state["session"] = run
    return app.run()


@pytest.fixture(scope="module")
def trained() -> dict[str, TrainingSession]:
    runs = {}
    for kind in KINDS:
        run = TrainingSession(SMALL.with_data(source(kind)), MonitorConfig())
        run.start()
        run.advance(seconds=60)
        runs[kind] = run
    return runs


@pytest.mark.parametrize("kind", KINDS)
def test_settings_match_the_loaded_data(kind: str) -> None:
    config = source(kind)
    data = config.load()
    assert config.output.task == data.task
    assert config.inputs == data.X_train.shape[1]
    assert config.output.units == (5 if kind == "five classes" else 1)


@pytest.mark.parametrize("view", PAGES)
@pytest.mark.parametrize("kind", KINDS)
def test_page_renders_before_and_after_training(
    kind: str, view: str, trained: dict[str, TrainingSession]
) -> None:
    new = TrainingSession(SMALL.with_data(source(kind)), MonitorConfig())
    assert not page(view, new).exception
    assert not page(view, trained[kind]).exception


def test_table_of_five_classes_counts_every_sample(
    trained: dict[str, TrainingSession],
) -> None:
    run = trained["five classes"]
    counts = np.array(predictions(run.network, run.data).data[0].z)
    assert counts.shape == (5, 5)
    assert counts.sum() == len(run.data.y_val)
    assert np.trace(counts) / counts.sum() == run.metrics["val_accuracy"]


def test_predicted_numbers_are_the_network_s(
    trained: dict[str, TrainingSession],
) -> None:
    run = trained["a number"]
    points = predictions(run.network, run.data).data[-1]
    np.testing.assert_array_equal(points.x, run.data.y_val[:, 0])
    np.testing.assert_array_equal(points.y, run.network.predict(run.data.X_val)[:, 0])


def test_saved_settings_need_the_same_file_and_never_contain_it() -> None:
    config = SMALL.with_data(source("a number"))
    text = config.to_json()
    assert RunConfig.from_json(text, table()) == config
    saved = json.loads(text)["data"]
    assert set(saved) == {
        "file",
        "digest",
        "features",
        "target",
        "predict_number",
        "seed",
        "validation_split",
        "normalize",
    }
    for other in (None, table(seed=1)):
        with pytest.raises(ValueError, match=r"your own file, shop\.csv"):
            RunConfig.from_json(text, other)


def test_saved_model_opens_with_the_file(
    trained: dict[str, TrainingSession],
) -> None:
    run = trained["five classes"]
    data = model_files.to_bytes(run)
    opened = model_files.from_bytes(data, table())
    assert opened.config == run.config
    X = run.data.X_val
    np.testing.assert_array_equal(opened.network.predict(X), run.network.predict(X))
    with pytest.raises(ValueError, match="your own file"):
        model_files.from_bytes(data)


@pytest.mark.parametrize(
    "change",
    [
        {"features": "size"},
        {"features": ["missing"]},
        {"features": []},
        {"features": [1]},
        {"features": [["size"]]},
        {"target": "size"},
        {"target": 3},
        {"target": ["price"]},
        {"predict_number": "yes"},
        {"validation_split": 5},
        {"seed": "x"},
        {"extra": 1},
        {"file": None, "digest": None},
        {"normalize": None},
    ],
)
def test_damaged_settings_are_rejected(change: dict[str, object]) -> None:
    raw = json.loads(SMALL.with_data(source("a number")).to_json())
    raw["data"] |= change
    with pytest.raises(ValueError):
        RunConfig.from_json(json.dumps(raw), table())


def test_switching_between_own_and_built_in_data() -> None:
    config = SMALL.with_data(source("five classes"))
    assert config.loss == "categorical_crossentropy"
    assert config.build().layers[-1].units == 5
    back = config.with_data(DataConfig("sine"))
    assert back.build().layers[-1].activation == "linear"
    with pytest.raises(ValueError, match=r"does not suit shop\.csv"):
        replace(config, loss="mse")


def open_file(app: AppTest, data: bytes, name: str) -> AppTest:
    app.segmented_control[0].set_value("Your own CSV file").run()
    return app.file_uploader[0].upload(name, data, "text/csv").run()


def csv_bytes() -> bytes:
    rng = np.random.default_rng(3)
    rows = [f"{a},{b},n{i},{a * 2 + b}" for i, (a, b) in enumerate(rng.random((40, 2)))]
    return "\n".join(["a,b,note,total", *rows]).encode()


def test_opening_a_file_on_the_page() -> None:
    app = page("datasets", TrainingSession(SMALL, MonitorConfig()))
    open_file(app, csv_bytes(), "mine.csv")
    assert not app.exception
    assert app.selectbox[0].value == "total"
    assert app.radio[0].value == "A number"
    assert app.multiselect[0].value == ["a", "b"]
    assert any("note" in t.value for t in app.text)
    next(b for b in app.button if b.label == "Use this data").click().run()
    assert not app.exception
    data = app.session_state["session"].config.data
    assert isinstance(data, TableConfig)
    assert (data.features, data.target) == (("a", "b"), "total")
    assert next(b for b in app.button if b.label == "Use this data").disabled


def test_unusable_file_is_explained() -> None:
    app = page("datasets", TrainingSession(SMALL, MonitorConfig()))
    open_file(app, b"a,b\n1,2\n", "short.csv")
    assert not app.exception
    assert "rows" in app.error[0].value


def test_unusable_choice_is_explained() -> None:
    app = page("datasets", TrainingSession(SMALL, MonitorConfig()))
    open_file(app, csv_bytes(), "mine.csv")
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    assert app.error
    assert not any(b.label == "Use this data" for b in app.button)
