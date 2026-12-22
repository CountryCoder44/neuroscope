"""Shared interfaces. This package depends on no other NeuroScope package."""

from neuroscope.contracts.diagnostics import Anomaly, HealthState, NeuronRef, Severity
from neuroscope.contracts.events import (
    BatchEnd,
    Callback,
    EpochEnd,
    TrainBegin,
    TrainEnd,
    TrainingCallback,
)
from neuroscope.contracts.layers import (
    FloatArray,
    LayerInfo,
    LayerObservation,
    NetworkObservation,
)
from neuroscope.contracts.models import (
    AblatableModel,
    AblationMask,
    InspectableModel,
)

__all__ = [
    "AblatableModel",
    "AblationMask",
    "Anomaly",
    "BatchEnd",
    "Callback",
    "EpochEnd",
    "FloatArray",
    "HealthState",
    "InspectableModel",
    "LayerInfo",
    "LayerObservation",
    "NetworkObservation",
    "NeuronRef",
    "Severity",
    "TrainBegin",
    "TrainEnd",
    "TrainingCallback",
]
