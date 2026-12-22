"""NeuroScope Monitor: neuron-level observability and anomaly detection."""

from neuroscope.monitor.detectors import (
    DeadNeuronDetector,
    DominantNeuronDetector,
    ExplodingGradientDetector,
    InactiveNeuronDetector,
    NumericalFailureDetector,
    RedundantNeuronDetector,
    SaturatedNeuronDetector,
    UnstableNeuronDetector,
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
    "DominantNeuronDetector",
    "ExplodingGradientDetector",
    "InactiveNeuronDetector",
    "LayerStatistics",
    "Monitor",
    "NetworkSnapshot",
    "NeuronHealth",
    "NumericalFailureDetector",
    "RedundantNeuronDetector",
    "SaturatedNeuronDetector",
    "UnstableNeuronDetector",
    "VanishingGradientDetector",
    "WeightOutlierDetector",
    "default_detectors",
]
