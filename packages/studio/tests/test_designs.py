"""Paired trials and the design comparison on Experiments."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from neuroscope.core.tables import read_csv
from neuroscope.studio.config import (
    PRESETS,
    LayerConfig,
    MonitorConfig,
    RunConfig,
    TableConfig,
)
from neuroscope.studio.designs import Comparison, conclusion, export, spread
from neuroscope.studio.session import TrainingSession

BASE = RunConfig(epochs=3)
DESIGNS = (BASE.hidden, (LayerConfig(5, "tanh"),))
MONITOR = MonitorConfig()


def test_identical_split_and_standalone_results() -> None:
    plan = Comparison(BASE, MONITOR, DESIGNS, (11, 12))
    data = BASE.data.load()
    for design in DESIGNS:
        for seed in plan.seeds:
            plan.advance(0)
            assert plan.active
            for key in ("X_train", "y_train", "X_val", "y_val"):
                np.testing.assert_array_equal(
                    getattr(data, key), getattr(plan.active.data, key)
                )
            standalone = TrainingSession(
                replace(BASE, hidden=design, seed=seed), MONITOR
            )
            standalone.start()
            standalone.advance(60)
            plan.advance(60)
            result = plan.results[-1]
            assert result.seed == seed
            assert result.val_loss == standalone.metrics["val_loss"]
            assert result.val_accuracy == standalone.metrics["val_accuracy"]
            assert result.flagged == len(standalone.monitor.report().flagged_neurons())
            assert result.parameters == standalone.network.parameter_count
    assert not plan.running


def test_wording() -> None:
    low = spread([1.0, 2.0, 3.0])
    for other in ([2.0, 4.0], [3.0, 5.0]):
        assert "within the variation between seeds" in conclusion(
            {"A": low, "B": spread(other)}
        )
    assert "A had the lowest" in conclusion({"B": spread([4.0, 5.0]), "A": low})


def test_failed_then_finished(tmp_path: Path) -> None:
    plan = Comparison(
        replace(BASE, learning_rate=100.0, epochs=4),
        MONITOR,
        ((LayerConfig(8, "linear"),) * 4, ()),
        (42,),
    )
    while plan.running:
        plan.advance()
    bad, good = plan.results
    assert bad.failure and bad.val_loss is None
    assert not good.failure and good.val_loss is not None
    export(plan.results, tmp_path / "runs.json")
    export(plan.results, tmp_path / "runs.csv")
    rows = json.loads((tmp_path / "runs.json").read_text())
    with (tmp_path / "runs.csv").open() as stream:
        table = list(csv.DictReader(stream))
    assert rows[0]["failure"] == table[0]["failure"] == bad.failure
    assert rows[1]["val_loss"] == float(table[1]["val_loss"]) == good.val_loss


def test_budget() -> None:
    with pytest.raises(ValueError, match="Total comparison epochs"):
        Comparison(replace(BASE, epochs=5000), MONITOR, DESIGNS, (1,))


def _page(run: TrainingSession) -> AppTest:
    app = AppTest.from_string(
        "from neuroscope.studio.views import experiments\nexperiments.render()",
        default_timeout=30,
    )
    app.session_state["session"] = run
    return app.run()


def _click(app: AppTest, name: str) -> None:
    next(b for b in app.button if b.label == name).click().run()
    assert not app.exception


@pytest.mark.parametrize("kind", ["Healthy Two Moons", "Iris", "Sine wave", "csv"])
def test_page(kind: str) -> None:
    if kind == "csv":
        rows = "x,y\n" + "\n".join(f"{i},{i % 2}" for i in range(80))
        config = BASE.with_data(
            TableConfig(read_csv(rows.encode(), "**table**.csv"), ("x",), "y")
        )
    else:
        config = PRESETS[kind][1]
    run = TrainingSession(replace(config, epochs=1), MONITOR)
    run.start()
    run.advance()
    before = run.network.predict(run.data.X_val).copy()
    app = _page(run)
    app.number_input[1].set_value(1).run()
    _click(app, "Compare designs")
    for _ in range(4):
        if app.dataframe:
            break
        app.run()
    assert not app.exception
    frame = app.dataframe[0].value
    assert len(frame) == 2
    text = " ".join(m.value for m in app.markdown)
    assert "One starting seed" in text and "had the lowest" not in text
    assert ("Validation accuracy" in frame) == run.classifies
    assert app.session_state["session"] is run
    np.testing.assert_array_equal(before, run.network.predict(run.data.X_val))
    app.selectbox[-1].select_index(1).run()
    _click(app, "Use this design")
    fresh = app.session_state["session"]
    assert fresh.config.hidden != run.config.hidden
    assert replace(fresh.config, hidden=run.config.hidden) == run.config
    assert fresh.trainer.epoch == 0
    assert not app.dataframe


def test_cancel_and_changed_settings() -> None:
    run = TrainingSession(replace(BASE, epochs=1), MONITOR)
    app = _page(run)
    _click(app, "Compare designs")
    _click(app, "Cancel comparison")
    assert app.dataframe
    assert app.session_state["design_comparison"].cancelled
    app.session_state["session"] = TrainingSession(BASE, MONITOR)
    app.run()
    assert not app.dataframe
    assert not app.exception
