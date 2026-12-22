"""Sequential feedforward network."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from neuroscope.contracts import (
    AblationMask,
    FloatArray,
    LayerInfo,
    LayerObservation,
    NetworkObservation,
    TrainingCallback,
)
from neuroscope.core.backprop import Gradients, backward, forward
from neuroscope.core.dense import Dense
from neuroscope.core.losses import Loss, get_loss
from neuroscope.core.metrics import binary_accuracy
from neuroscope.core.optimizers import Optimizer, make_optimizer
from neuroscope.core.trainer import EarlyStopping, History, Trainer
from neuroscope.core.validation import as_features, as_targets


class Network:
    """A stack of :class:`Dense` layers trained by backpropagation.

    Args:
        input_size: Number of input features.
        seed: Seeds weight initialization and mini-batch shuffling. The same
            seed, data, and configuration give the same results.
    """

    def __init__(self, input_size: int, seed: int | None = None) -> None:
        """Create a network with no layers."""
        if input_size < 1:
            raise ValueError("input_size must be at least 1.")
        self.input_size = input_size
        self.seed = seed
        self.layers: list[Dense] = []
        self.weights: list[FloatArray] = []
        self.biases: list[FloatArray] = []
        init_seed, self._shuffle_seed = np.random.SeedSequence(seed).spawn(2)
        self._init_rng = np.random.default_rng(init_seed)
        self._loss: Loss | None = None
        self._optimizer: Optimizer | None = None

    def save(self, path: str | Path, metadata: dict[str, object] | None = None) -> None:
        """Atomically save the model and optional JSON metadata."""
        from neuroscope.core.serialization import save

        save(self, path, metadata)

    @classmethod
    def load(cls, path: str | Path) -> Network:
        """Load a model with fresh optimizer state."""
        from neuroscope.core.serialization import load

        return load(path)

    def add(self, layer: Dense) -> Network:
        """Append a layer, initialize it, and return the network."""
        if self._optimizer is not None:
            raise RuntimeError("Add every layer before calling compile().")
        inputs = self.layers[-1].units if self.layers else self.input_size
        weights, biases = layer.initialize(inputs, self._init_rng)
        self.layers.append(layer)
        self.weights.append(weights)
        self.biases.append(biases)
        return self

    def compile(
        self,
        optimizer: str | Optimizer = "sgd",
        loss: str = "binary_crossentropy",
        learning_rate: float = 0.01,
    ) -> None:
        """Choose the optimizer and loss, resetting any optimizer state.

        ``learning_rate`` is ignored when an optimizer instance is passed.
        """
        if not self.layers:
            raise RuntimeError("Add at least one layer before calling compile().")
        chosen = get_loss(loss)
        if loss == "binary_crossentropy" and self.layers[-1].activation != "sigmoid":
            raise ValueError(
                "binary_crossentropy needs probabilities: give the output layer "
                "a sigmoid activation."
            )
        self._loss = chosen
        self._optimizer = (
            make_optimizer(optimizer, learning_rate)
            if isinstance(optimizer, str)
            else optimizer
        )

    @property
    def loss(self) -> Loss:
        """The compiled loss."""
        if self._loss is None:
            raise RuntimeError("Call compile() first.")
        return self._loss

    @property
    def optimizer(self) -> Optimizer:
        """The compiled optimizer."""
        if self._optimizer is None:
            raise RuntimeError("Call compile() first.")
        return self._optimizer

    @property
    def parameters(self) -> list[FloatArray]:
        """Live parameter arrays, ordered ``W0, b0, W1, b1, ...``."""
        return [p for pair in zip(self.weights, self.biases, strict=True) for p in pair]

    @property
    def parameter_count(self) -> int:
        """Total number of trainable values."""
        return sum(p.size for p in self.parameters)

    def trainer(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        epochs: int = 1,
        batch_size: int = 32,
        validation_data: tuple[ArrayLike, ArrayLike] | None = None,
        callbacks: Sequence[TrainingCallback] = (),
        early_stopping: EarlyStopping | None = None,
        clip_norm: float | None = None,
    ) -> Trainer:
        """Create a :class:`Trainer` that can be advanced one epoch at a time."""
        features, targets = self._data(X, y)
        return Trainer(
            self,
            features,
            targets,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=self._data(*validation_data) if validation_data else None,
            callbacks=callbacks,
            early_stopping=early_stopping,
            clip_norm=clip_norm,
            rng=np.random.default_rng(self._shuffle_seed),
        )

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        epochs: int = 1,
        batch_size: int = 32,
        validation_data: tuple[ArrayLike, ArrayLike] | None = None,
        callbacks: Sequence[TrainingCallback] = (),
        early_stopping: EarlyStopping | None = None,
        clip_norm: float | None = None,
    ) -> History:
        """Train to completion and return the metrics of every epoch."""
        return self.trainer(
            X,
            y,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            early_stopping=early_stopping,
            clip_norm=clip_norm,
        ).run()

    def predict(
        self, X: ArrayLike, *, disabled: AblationMask | None = None
    ) -> FloatArray:
        """Return outputs of shape ``(samples, output_units)``.

        ``disabled`` maps layer indices to neurons whose outputs are replaced
        by zero for this call only. Parameters are never changed.
        """
        features = as_features(X, self.input_size)
        _, activations = forward(self, features, disabled)
        return activations[-1]

    def evaluate(self, X: ArrayLike, y: ArrayLike) -> dict[str, float]:
        """Return the loss, plus accuracy for binary classification."""
        features, targets = self._data(X, y)
        outputs = self.predict(features)
        with np.errstate(over="ignore", invalid="ignore"):  # Trainer checks this.
            results = {"loss": self.loss.value(targets, outputs)}
        if self.loss.name == "binary_crossentropy":
            results["accuracy"] = binary_accuracy(targets, outputs)
        return results

    def gradients(self, X: ArrayLike, y: ArrayLike) -> Gradients:
        """Compute loss gradients for one batch without updating anything."""
        return backward(self, *self._data(X, y))

    def layer_info(self) -> tuple[LayerInfo, ...]:
        """Describe the layers in forward order."""
        last = len(self.layers) - 1
        return tuple(
            LayerInfo(
                index=i,
                name="output" if i == last else f"hidden_{i + 1}",
                inputs=self.weights[i].shape[0],
                units=layer.units,
                activation=layer.activation,
                is_output=i == last,
            )
            for i, layer in enumerate(self.layers)
        )

    def inspect(self, X: ArrayLike, y: ArrayLike | None = None) -> NetworkObservation:
        """Observe every layer on ``X``, with gradients when ``y`` is given."""
        features = as_features(X, self.input_size)
        grads = None if y is None else self.gradients(features, y)
        activations = (
            grads.activations if grads is not None else forward(self, features)[1]
        )
        last = len(self.layers) - 1
        return NetworkObservation(
            layers=tuple(
                LayerObservation(
                    info=info,
                    activations=activations[i],
                    weights=self.weights[i].copy(),
                    biases=self.biases[i].copy(),
                    outgoing_weights=None if i == last else self.weights[i + 1].copy(),
                    activation_gradients=grads.activation_gradients[i]
                    if grads
                    else None,
                    weight_gradients=grads.weights[i] if grads else None,
                    bias_gradients=grads.biases[i] if grads else None,
                )
                for i, info in enumerate(self.layer_info())
            ),
            loss=grads.loss if grads is not None else None,
        )

    def summary(self) -> str:
        """Return a table of layers, shapes, and parameter counts."""
        rows = [f"{'Layer':<12}{'Activation':<14}{'Shape':<14}{'Parameters':>10}"]
        for info in self.layer_info():
            count = (info.inputs + 1) * info.units
            shape = f"{info.inputs} -> {info.units}"
            rows.append(f"{info.name:<12}{info.activation:<14}{shape:<14}{count:>10,}")
        rows.append(f"Total parameters: {self.parameter_count:,}")
        return "\n".join(rows)

    def _data(self, X: ArrayLike, y: ArrayLike) -> tuple[FloatArray, FloatArray]:
        if not self.layers:
            raise RuntimeError("Add at least one layer first.")
        features = as_features(X, self.input_size)
        targets = as_targets(y, len(features), self.layers[-1].units)
        if self.loss.name == "binary_crossentropy" and (
            np.any((targets < 0) | (targets > 1))
        ):
            raise ValueError("binary_crossentropy targets must be between 0 and 1.")
        return features, targets
