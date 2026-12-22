"""Detects NaN and infinite values."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import BatchEnd, FloatArray, Severity
from neuroscope.monitor.detectors.base import Finding, LayerContext

_FACTORS = (
    "The learning rate is too high and values overflowed",
    "Gradients grew without bound",
    "Input features are very large",
)
_ACTIONS = (
    "Lower the learning rate, then retrain from a fresh initialization",
    "Enable gradient clipping",
    "Normalize the input features",
    "Look at the earliest affected layer first: bad values spread forward",
)


@dataclass(frozen=True, slots=True)
class NumericalFailureDetector:
    """Reports non-finite numbers immediately, without waiting for persistence."""

    patience: int = 1
    name: str = "numerical_failure"

    def detect(self, layer: LayerContext) -> Iterable[Finding]:
        """Return neurons with any non-finite activation, parameter, or gradient."""
        o = layer.observation
        info = o.info
        arrays: dict[str, FloatArray | None] = {
            "activations": o.activations,
            "weights": o.weights,
            "bias": o.biases[None, :],
            "activation gradients": o.activation_gradients,
            "weight gradients": o.weight_gradients,
            "bias gradient": None
            if o.bias_gradients is None
            else o.bias_gradients[None, :],
        }
        present = {k: v for k, v in arrays.items() if v is not None}
        bad = {k: (~np.isfinite(v)).sum(axis=0) for k, v in present.items()}
        for j in np.flatnonzero(sum(bad.values())):
            where = [k for k, count in bad.items() if count[j]]
            nan = sum(int(np.isnan(v[:, j]).sum()) for v in present.values())
            total = sum(int(count[j]) for count in bad.values())
            yield Finding(
                detector=self.name,
                layer=info.index,
                neuron=int(j),
                severity=Severity.CRITICAL,
                observed=float(total),
                expected="only finite values",
                threshold=0.0,
                explanation=(
                    f"NaN or infinite values were found in this neuron's "
                    f"{', '.join(where)}. Results from this network can no longer "
                    "be trusted."
                ),
                contributing_factors=_FACTORS,
                suggested_actions=_ACTIONS,
                evidence={"nan_values": nan, "infinite_values": total - nan},
            )

    def check_batch(self, event: BatchEnd) -> Finding | None:
        """Report a non-finite batch loss or gradient."""
        if event.gradients_finite and np.isfinite(event.loss):
            return None
        return Finding(
            detector=self.name,
            layer=None,
            neuron=None,
            severity=Severity.CRITICAL,
            observed=event.loss,
            expected="a finite loss and finite gradients",
            threshold=0.0,
            explanation=(
                f"The loss or a gradient became NaN or infinite in epoch "
                f"{event.epoch}, batch {event.batch}."
            ),
            contributing_factors=_FACTORS,
            suggested_actions=_ACTIONS,
            evidence={"gradients_finite": float(event.gradients_finite)},
        )
