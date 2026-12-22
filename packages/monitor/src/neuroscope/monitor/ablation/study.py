"""Compare predictions on fixed samples using call-local masks."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from neuroscope.contracts import (
    AblatableModel,
    AblationMask,
    Anomaly,
    FloatArray,
    NeuronRef,
)

from .results import AblationResult


@dataclass(frozen=True)
class _Evaluation:
    predictions: FloatArray
    loss: float
    classes: FloatArray | None = None
    accuracy: float | None = None
    confidence: float | None = None


def _delta(before: float | None, after: float | None) -> float | None:
    return None if before is None or after is None else after - before


def _index(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise IndexError(f"Expected an integer index, got {value!r}")
    return int(value)


class AblationStudy:
    """Cache one baseline for a fixed model and evaluation set."""

    def __init__(
        self,
        model: AblatableModel,
        X: FloatArray,
        y: FloatArray,
        *,
        loss: Callable[[FloatArray, FloatArray], float],
        task: Literal["binary", "multiclass", "regression"],
    ) -> None:
        """Snapshot samples and score unmasked predictions once."""
        if task not in ("binary", "multiclass", "regression"):
            raise ValueError(f"Unknown task: {task}")
        if not X.ndim or not y.ndim or not X.size or not y.size:
            raise ValueError("X and y must contain non-empty samples")
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        self._model = model
        self._layers = {info.index: info for info in model.layer_info()}
        self._X = X.copy()
        self._y = y.copy()
        self._loss = loss
        self._task = task
        self._base = self._evaluate(None)

    def _evaluate(self, mask: AblationMask | None) -> _Evaluation:
        p = self._model.predict(self._X, disabled=mask).copy()
        if p.ndim != 2 or len(p) != len(self._y) or not p.size:
            raise ValueError("Expected predictions shaped (samples, output_units)")
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            score = float(self._loss(self._y.copy(), p.copy()))
            if self._task == "regression":
                return _Evaluation(p, score)
            y = self._y
            if self._task == "binary":
                if p.shape[1] != 1:
                    raise ValueError("Binary predictions need one probability per row")
                labels = (p[:, 0] >= 0.5).astype(float)
                confidence = np.maximum(p, 1 - p)
            else:
                if p.shape[1] < 2:
                    raise ValueError("Multiclass predictions need at least two columns")
                labels = p.argmax(axis=1).astype(float)
                confidence = p.max(axis=1)
                if y.shape == p.shape:
                    y = y.argmax(axis=1).astype(float)
            if y.shape not in ((len(p),), (len(p), 1)):
                raise ValueError("Expected class labels or multiclass one-hot targets")
            valid = bool(np.isfinite(p).all())
            accuracy = (
                float(np.mean(labels == y.reshape(-1)))
                if valid and np.isfinite(self._y).all()
                else np.nan
            )
            return _Evaluation(
                p,
                score,
                labels if valid else None,
                accuracy,
                float(confidence.mean()) if valid else np.nan,
            )

    def _width(self, layer: int) -> int:
        info = self._layers.get(_index(layer))
        if info is None:
            raise IndexError(f"Unknown layer {layer}")
        if info.is_output:
            raise ValueError(f"Cannot ablate output layer {layer}")
        return info.units

    def _selection(self, neurons: Iterable[NeuronRef]) -> tuple[NeuronRef, ...]:
        refs: dict[NeuronRef, None] = {}
        for ref in neurons:
            if not isinstance(ref, NeuronRef):
                raise TypeError("Expected a NeuronRef")
            if not 0 <= _index(ref.neuron) < self._width(ref.layer):
                raise IndexError(f"Unknown neuron {ref}")
            refs[NeuronRef(int(ref.layer), int(ref.neuron))] = None
        if not refs:
            raise ValueError("Select at least one hidden neuron")
        return tuple(refs)

    def ablate(self, neurons: NeuronRef | Iterable[NeuronRef]) -> AblationResult:
        """Disable the unique selected neurons together in a single prediction."""
        refs = self._selection([neurons] if isinstance(neurons, NeuronRef) else neurons)
        mask: dict[int, list[int]] = {}
        for ref in refs:
            mask.setdefault(ref.layer, []).append(ref.neuron)
        a, b = self._base, self._evaluate(mask)
        if a.predictions.shape != b.predictions.shape:
            raise ValueError("Prediction shape changed during ablation")
        with np.errstate(invalid="ignore", over="ignore"):
            change = float(np.abs(b.predictions - a.predictions).mean())
        flips = None
        if self._task != "regression":
            flips = (
                float(np.mean(a.classes != b.classes))
                if a.classes is not None and b.classes is not None
                else np.nan
            )
        warnings = []
        if len(self._X) < 30:
            warnings.append("Small evaluation set. Effects may vary on other samples.")
        if len(refs) > 1:
            warnings.append("Joint effects may include interactions between neurons.")
        if change <= 1e-8:
            warnings.append(
                "Little prediction change. Redundant neurons can compensate."
                " A small effect does not prove a neuron is useless."
            )
        if (
            not np.isfinite([a.loss, b.loss, b.loss - a.loss, change]).all()
            or not np.isfinite(self._y).all()
        ):
            warnings.append("Non-finite values detected. Interpret metrics with care.")
        return AblationResult(
            refs,
            a.loss,
            b.loss,
            b.loss - a.loss,
            a.accuracy,
            b.accuracy,
            _delta(a.accuracy, b.accuracy),
            change,
            flips,
            a.confidence,
            b.confidence,
            _delta(a.confidence, b.confidence),
            tuple(warnings),
        )

    def ablate_each(
        self, neurons: Iterable[NeuronRef] | None = None
    ) -> list[AblationResult]:
        """Test each unique neuron independently, defaulting to all hidden units."""
        if neurons is None:
            neurons = (
                NeuronRef(info.index, j)
                for info in self._layers.values()
                if not info.is_output
                for j in range(info.units)
            )
        return [self.ablate(ref) for ref in self._selection(neurons)]

    def ablate_layer(
        self, layer: int, neurons: Iterable[int] | None = None
    ) -> AblationResult:
        """Disable all or selected units of one hidden layer together."""
        width = self._width(layer)
        return self.ablate(
            NeuronRef(layer, j) for j in (range(width) if neurons is None else neurons)
        )

    def ablate_flagged(self, anomalies: Iterable[Anomaly]) -> AblationResult:
        """Jointly test unique neurons named by active anomalies."""
        refs = []
        for anomaly in anomalies:
            if anomaly.active and anomaly.neuron is not None:
                if anomaly.layer is None:
                    raise ValueError("A flagged neuron needs a layer")
                refs.append(NeuronRef(anomaly.layer, anomaly.neuron))
        return self.ablate(refs)
