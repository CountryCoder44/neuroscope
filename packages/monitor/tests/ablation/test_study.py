import csv
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest

from neuroscope.contracts import (
    AblatableModel,
    AblationMask,
    Anomaly,
    FloatArray,
    LayerInfo,
    NetworkObservation,
    NeuronRef,
    Severity,
)
from neuroscope.monitor.ablation import AblationStudy, export_csv, export_json

X = np.array([[0.6, 0.2], [0.1, 0.3]])
Y = np.array([[1.0], [0.0]])
A, B = NeuronRef(0, 0), NeuronRef(0, 1)


def mse(y: FloatArray, p: FloatArray) -> float:
    return float(np.mean((y - p) ** 2))


class Fake:
    def __init__(self, multi: bool = False) -> None:
        self.weights = np.eye(2)
        self.output = np.eye(2) if multi else np.ones((2, 1))
        self.calls: list[AblationMask | None] = []
        self.fail = False

    def layer_info(self) -> tuple[LayerInfo, ...]:
        return (
            LayerInfo(0, "hidden", 2, 2, "linear"),
            LayerInfo(1, "output", 2, self.output.shape[1], "linear", True),
        )

    def inspect(self, X: FloatArray, y: FloatArray | None = None) -> NetworkObservation:
        return NetworkObservation(())

    def predict(
        self, X: FloatArray, *, disabled: AblationMask | None = None
    ) -> FloatArray:
        self.calls.append(disabled)
        hidden = X @ self.weights
        if disabled:
            hidden[:, list(disabled[0])] = 0
        if self.fail:
            raise RuntimeError("predict")
        return hidden @ self.output

    def snapshot(self) -> bytes:
        return self.weights.tobytes() + self.output.tobytes()


def test_binary() -> None:
    model = Fake()
    assert isinstance(model, AblatableModel)
    study = AblationStudy(model, X, Y, loss=mse, task="binary")
    r = study.ablate(A)
    assert (r.baseline_loss, r.ablated_loss, r.loss_delta) == pytest.approx(
        (0.1, 0.365, 0.265)
    )
    assert (r.baseline_accuracy, r.ablated_accuracy, r.accuracy_delta) == (1, 0.5, -0.5)
    assert r.mean_absolute_prediction_change == pytest.approx(0.35)
    assert r.class_change_fraction == 0.5
    assert (
        r.baseline_confidence,
        r.ablated_confidence,
        r.confidence_delta,
    ) == pytest.approx((0.7, 0.75, 0.05))
    assert "Small" in r.warnings[0]
    with pytest.raises(FrozenInstanceError):
        r.loss_delta = 0
    assert [v.neurons for v in study.ablate_each()] == [(A,), (B,)]
    assert study.ablate_layer(0, [0]) == r
    assert model.calls == [None, {0: [0]}, {0: [0]}, {0: [1]}, {0: [0]}]


def test_multiclass() -> None:
    study = AblationStudy(
        Fake(True),
        np.array([[0.8, 0.2], [0.3, 0.7]]),
        np.eye(2),
        loss=mse,
        task="multiclass",
    )
    r = study.ablate(A)
    assert r.accuracy_delta == -0.5
    assert r.class_change_fraction == 0.5
    assert r.confidence_delta == pytest.approx(-0.3)
    assert r.mean_absolute_prediction_change == pytest.approx(0.275)


def test_flagged() -> None:
    study = AblationStudy(Fake(), X, Y, loss=mse, task="regression")
    flag = Anomaly(
        "id", "test", Severity.WARNING, 0, 0, 1, 1, 1, 0.0, "positive", 0.0, "test"
    )
    other = replace(flag, neuron=1)
    assert study.ablate_flagged(
        [flag, flag, replace(flag, neuron=None), replace(other, recovered_epoch=2)]
    ) == study.ablate(A)
    r = study.ablate_flagged([flag, other])
    assert r == study.ablate_layer(0) == study.ablate([A, B])
    assert r.ablated_loss == 0.5
    assert r.accuracy_delta is r.confidence_delta is r.class_change_fraction is None
    assert any("Joint" in w for w in r.warnings)
    with pytest.raises(ValueError, match="at least"):
        study.ablate_flagged([])


@pytest.mark.parametrize("failure", ["predict", "loss", "none"])
def test_parameters(failure: str) -> None:
    model = Fake()
    before = model.snapshot()

    def loss(y: FloatArray, p: FloatArray) -> float:
        if failure == "loss" and len(model.calls) == 3:
            raise RuntimeError("loss")
        model.fail = failure == "predict" and len(model.calls) == 2
        return mse(y, p)

    study = AblationStudy(model, X, Y, loss=loss, task="binary")
    if failure == "none":
        study.ablate_each()
    else:
        with pytest.raises(RuntimeError, match=failure):
            study.ablate_each()
    assert len(model.calls) == 3
    assert model.snapshot() == before


def test_errors() -> None:
    for x, y in [(X[:0], Y[:0]), (X, Y[:1]), (X, Y[:0])]:
        with pytest.raises(ValueError):
            AblationStudy(Fake(), x, y, loss=mse, task="binary")
    study = AblationStudy(Fake(), X, Y, loss=mse, task="binary")
    for ref in [NeuronRef(-1, 0), NeuronRef(2, 0), NeuronRef(0, -1), NeuronRef(0, 2)]:
        with pytest.raises(IndexError):
            study.ablate(ref)
    with pytest.raises(ValueError, match="output"):
        study.ablate_layer(1)
    with pytest.raises(ValueError, match="at least"):
        study.ablate_each([])
    with pytest.raises(ValueError, match="at least"):
        study.ablate_layer(0, [])


def test_little_change() -> None:
    r = AblationStudy(Fake(), np.zeros_like(X), Y, loss=mse, task="binary").ablate(A)
    assert any("Redundant" in w for w in r.warnings)


def test_nonfinite_exports(tmp_path: Path) -> None:
    x = X.copy()
    x[0, 0] = np.nan
    r = AblationStudy(Fake(), x, Y, loss=lambda y, p: np.inf, task="binary").ablate(A)
    assert np.isnan(r.baseline_accuracy)
    assert np.isnan(r.class_change_fraction)
    assert np.isnan(r.mean_absolute_prediction_change)
    assert any("Non-finite" in w for w in r.warnings)
    export_json([r], tmp_path / "a.json")
    export_csv([r], tmp_path / "a.csv")
    row = json.loads((tmp_path / "a.json").read_text())[0]
    with (tmp_path / "a.csv").open(newline="") as stream:
        csv_row = next(csv.DictReader(stream))
    assert row["neurons"] == json.loads(csv_row["neurons"]) == [[0, 0]]
    assert row["warnings"] == json.loads(csv_row["warnings"]) == list(r.warnings)
    assert row["loss_delta"] == csv_row["loss_delta"] == "nan"
    assert row["baseline_loss"] == csv_row["baseline_loss"] == "inf"
