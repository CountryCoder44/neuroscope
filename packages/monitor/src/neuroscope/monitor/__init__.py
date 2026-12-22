"""NeuroScope Monitor: neuron-level observability and anomaly detection."""

from neuroscope.monitor.detectors import (
    DeadNeuronDetector,
    ExplodingGradientDetector,
    InactiveNeuronDetector,
    NumericalFailureDetector,
    RedundantNeuronDetector,
    SaturatedNeuronDetector,
    VanishingGradientDetector,
    WeightOutlierDetector,
    default_detectors,
)
from neuroscope.monitor.monitor import Monitor
from neuroscope.monitor.report import DiagnosticReport, NeuronHealth
from neuroscope.monitor.statistics import (
    STATISTICS,
    LayerStatistics,
    NetworkSnapshot,
)

__all__ = [
    "STATISTICS",
    "DeadNeuronDetector",
    "DiagnosticReport",
    "ExplodingGradientDetector",
    "InactiveNeuronDetector",
    "LayerStatistics",
    "Monitor",
    "NetworkSnapshot",
    "NeuronHealth",
    "NumericalFailureDetector",
    "RedundantNeuronDetector",
    "SaturatedNeuronDetector",
    "VanishingGradientDetector",
    "WeightOutlierDetector",
    "default_detectors",
]
