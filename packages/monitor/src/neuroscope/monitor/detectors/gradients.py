"""Detects layers whose gradients are far too small or too large."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from neuroscope.contracts import FloatArray, Severity
from neuroscope.monitor.detectors.base import Finding, LayerContext
from neuroscope.monitor.statistics import LayerStatistics


def typical_gradient(layer: LayerStatistics) -> float:
    """Return the root mean square gradient of a layer's weights and biases.

    Averaging over parameters lets layers of different sizes be compared.
    """
    # Each neuron's norm covers its weights and its bias.
    return _rms(layer.parameter_gradient_norm) / float(np.sqrt(layer.info.inputs + 1))


def _rms(values: FloatArray) -> float:
    """Return the root mean square, scaled so that squaring cannot overflow."""
    largest = float(np.abs(values).max())
    if largest == 0 or not np.isfinite(largest):
        return largest
    return largest * float(np.sqrt(np.mean((values / largest) ** 2)))


@dataclass(frozen=True, slots=True)
class VanishingGradientDetector:
    """Flags layers that get far smaller gradients than another layer.

    Small gradients alone are not a problem: they are small everywhere once a
    network has converged. A layer starved relative to the rest of the network
    is learning much more slowly than it.
    """

    threshold: float = 1e-3
    patience: int = 5
    name: str = "vanishing_gradient"

    def detect(self, layer: LayerContext) -> Iterable[Finding]:
        """Compare this layer's gradient with the largest in the network."""
        own = typical_gradient(layer.statistics)
        largest = max((typical_gradient(s) for s in layer.network), default=0.0)
        if not (np.isfinite(own) and np.isfinite(largest)) or largest == 0:
            return
        ratio = own / largest
        if ratio >= self.threshold:
            return
        yield Finding(
            detector=self.name,
            layer=layer.statistics.info.index,
            neuron=None,
            severity=Severity.WARNING,
            observed=ratio,
            expected=f"at least {self.threshold:g} of the largest layer's gradient",
            threshold=self.threshold,
            explanation=(
                f"This layer's typical gradient is {own:.2g}, only {ratio:.2g} times "
                "that of the layer with the largest. It is barely learning while other "
                "layers are."
            ),
            contributing_factors=(
                "Many sigmoid or tanh layers each shrink the gradient",
                "Neurons in this layer or a later one are saturated or dead",
                "Later layers have very small weights",
            ),
            suggested_actions=(
                "Use ReLU or Leaky ReLU in hidden layers",
                "Use fewer layers",
                "Check this layer and later ones for saturated or dead neurons",
            ),
            evidence={"typical_gradient": own, "largest_layer_gradient": largest},
        )


@dataclass(frozen=True, slots=True)
class ExplodingGradientDetector:
    """Flags sudden or extreme growth in a layer's gradients.

    A layer is flagged when its gradient is ``threshold`` times its recent
    median and also larger than at the start of that window, or when it is
    ``weight_ratio`` times the layer's typical weight. The start-of-window rule
    ignores harmless noise around tiny values late in training.
    """

    threshold: float = 10.0
    weight_ratio: float = 10.0
    min_history: int = 5
    patience: int = 2
    name: str = "exploding_gradient"

    def detect(self, layer: LayerContext) -> Iterable[Finding]:
        """Compare this layer's gradient with its past and with its weights."""
        own = typical_gradient(layer.statistics)
        if not np.isfinite(own):
            return  # The numerical failure detector reports this.
        weight = _rms(layer.observation.weights)
        past = [typical_gradient(s) for s in layer.earlier]
        median = float(np.median(past)) if len(past) >= self.min_history else np.nan
        if median > 0 and own > self.threshold * median and own > past[0]:
            observed, limit = own / median, self.threshold
            expected = f"at most {limit:g} times the recent median"
            reason = f"{observed:.1f} times its recent median of {median:.2g}"
        elif weight > 0 and own > self.weight_ratio * weight:
            observed, limit = own / weight, self.weight_ratio
            expected = f"at most {limit:g} times the typical weight"
            reason = f"{observed:.1f} times the layer's typical weight of {weight:.2g}"
        else:
            return
        yield Finding(
            detector=self.name,
            layer=layer.statistics.info.index,
            neuron=None,
            severity=Severity.HIGH,
            observed=observed,
            expected=expected,
            threshold=limit,
            explanation=(
                f"This layer's typical gradient is {own:.2g}, {reason}. Updates this "
                "large can undo what the network has learned or lead to overflow."
            ),
            contributing_factors=(
                "The learning rate is too high",
                "Inputs or targets are not normalized",
                "Large weights multiply the gradient at every layer",
            ),
            suggested_actions=(
                "Lower the learning rate",
                "Enable gradient clipping",
                "Normalize inputs, and targets when predicting numbers",
            ),
            evidence={"typical_gradient": own, "typical_weight": weight},
        )
