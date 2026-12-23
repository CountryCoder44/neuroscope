"""The ranges Studio's controls allow, also applied to files that are opened."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T", int, float)


@dataclass(frozen=True, slots=True)
class Limit(Generic[T]):
    """An inclusive range. Whole-number ranges accept only whole numbers."""

    name: str
    low: T
    high: T

    @property
    def range(self) -> tuple[T, T]:
        """The bounds, in the order Streamlit's controls expect."""
        return self.low, self.high

    def check(self, value: object) -> None:
        """Raise ``ValueError`` if the value is the wrong type or out of range."""
        allowed = (int, float) if isinstance(self.low, float) else (int,)
        if (
            isinstance(value, bool)
            or not isinstance(value, allowed)
            or not self.low <= value <= self.high
        ):
            raise ValueError(
                f"{self.name} must be from {self.low:g} to {self.high:g} in Studio."
            )


HIDDEN_LAYERS = Limit("Hidden layers", 0, 6)
UNITS = Limit("Neurons in a layer", 1, 256)
BIAS = Limit("Starting bias", -100.0, 100.0)
LEARNING_RATE = Limit("Learning rate", 1e-5, 100.0)
BATCH_SIZE = Limit("Batch size", 1, 4096)
EPOCHS = Limit("Epochs", 1, 5000)
SEED = Limit("Seed", 0, 2**31 - 1)
SAMPLES = Limit("Samples", 50, 5000)
NOISE = Limit("Noise", 0.0, 0.6)
VALIDATION_SPLIT = Limit("Validation share", 0.1, 0.5)
DESIGNS = Limit("Designs", 2, 6)
DESIGN_SEEDS = Limit("Starting seeds", 1, 5)
DESIGN_EPOCHS = Limit("Total comparison epochs", 1, 3000)
