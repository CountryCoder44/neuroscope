"""Anomaly detectors. Each can be configured, tested, and omitted on its own."""

from neuroscope.monitor.detectors.base import (
    Detector,
    Finding,
    FindingKey,
    LayerContext,
)
from neuroscope.monitor.detectors.dead_neuron import DeadNeuronDetector
from neuroscope.monitor.detectors.dominant import DominantNeuronDetector
from neuroscope.monitor.detectors.gradients import (
    ExplodingGradientDetector,
    VanishingGradientDetector,
)
from neuroscope.monitor.detectors.inactive import InactiveNeuronDetector
from neuroscope.monitor.detectors.numerical import NumericalFailureDetector
from neuroscope.monitor.detectors.redundant import RedundantNeuronDetector
from neuroscope.monitor.detectors.saturated import SaturatedNeuronDetector
from neuroscope.monitor.detectors.unstable import UnstableNeuronDetector
from neuroscope.monitor.detectors.weight_outlier import WeightOutlierDetector


def default_detectors() -> tuple[Detector, ...]:
    """Return every detector with its default configuration."""
    return (
        DeadNeuronDetector(),
        SaturatedNeuronDetector(),
        InactiveNeuronDetector(),
        RedundantNeuronDetector(),
        DominantNeuronDetector(),
        UnstableNeuronDetector(),
        WeightOutlierDetector(),
        VanishingGradientDetector(),
        ExplodingGradientDetector(),
        NumericalFailureDetector(),
    )


__all__ = [
    "DeadNeuronDetector",
    "Detector",
    "DominantNeuronDetector",
    "ExplodingGradientDetector",
    "Finding",
    "FindingKey",
    "InactiveNeuronDetector",
    "LayerContext",
    "NumericalFailureDetector",
    "RedundantNeuronDetector",
    "SaturatedNeuronDetector",
    "UnstableNeuronDetector",
    "VanishingGradientDetector",
    "WeightOutlierDetector",
    "default_detectors",
]
