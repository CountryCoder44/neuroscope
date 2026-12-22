"""NeuroScope Core: neural networks implemented directly in NumPy."""

from neuroscope.core.activations import ACTIVATIONS
from neuroscope.core.backprop import Gradients
from neuroscope.core.dense import Dense
from neuroscope.core.losses import LOSSES
from neuroscope.core.network import Network
from neuroscope.core.optimizers import OPTIMIZERS, SGD, Adam
from neuroscope.core.serialization import ModelFileError, read_metadata
from neuroscope.core.trainer import EarlyStopping, History, Trainer

__all__ = [
    "ACTIVATIONS",
    "LOSSES",
    "OPTIMIZERS",
    "SGD",
    "Adam",
    "Dense",
    "EarlyStopping",
    "Gradients",
    "History",
    "ModelFileError",
    "Network",
    "Trainer",
    "read_metadata",
]
