"""Anomaly detectors. Each can be configured, tested, and omitted on its own."""

from neuroscope.monitor.detectors.base import (
    Detector,
    Finding,
    FindingKey,
    LayerContext,
)
from neuroscope.monitor.detectors.dead_neuron import DeadNeuronDetector
from neuroscope.monitor.detectors.numerical import NumericalFailureDetector
from neuroscope.monitor.detectors.weight_outlier import WeightOutlierDetector


def default_detectors() -> tuple[Detector, ...]:
    """Return every detector with its default configuration."""
    return (DeadNeuronDetector(), WeightOutlierDetector(), NumericalFailureDetector())


__all__ = [
    "DeadNeuronDetector",
    "Detector",
    "Finding",
    "FindingKey",
    "LayerContext",
    "NumericalFailureDetector",
    "WeightOutlierDetector",
    "default_detectors",
]
