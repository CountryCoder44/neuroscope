"""Exact epoch-boundary snapshots for built-in Core optimizers."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from neuroscope.contracts import FloatArray, TrainingCallback
from neuroscope.core._checkpoint_state import encode, fingerprint, integer, validate
from neuroscope.core._records import (
    CHECKPOINT,
    read_arrays,
    read_records,
    write_records,
)
from neuroscope.core.network import Network
from neuroscope.core.optimizers import SGD, Adam
from neuroscope.core.serialization import ModelFileError, _header, _network, _parse
from neuroscope.core.trainer import Trainer


def _buffers(model: Network) -> list[list[FloatArray]]:
    opt = model.optimizer
    if type(opt) is SGD:
        return [opt._velocity]
    if type(opt) is Adam:
        return [opt._m, opt._v]
    raise ModelFileError("Checkpoints support only SGD and Adam")


def save(
    trainer: Trainer, path: str | Path, metadata: dict[str, object] | None = None
) -> None:
    """Persist a compiled network, optimizer buffers and trainer state."""
    model = trainer.network
    header = _header(model, metadata)
    _, shapes = _parse(header)
    state = encode(trainer)
    validate(state)
    buffers = _buffers(model)
    initialized = bool(buffers[0])
    opt = model.optimizer
    steps = opt._t if isinstance(opt, Adam) else None
    if steps is not None and (integer(steps, "Adam step count") > 0) != initialized:
        raise ModelFileError("Inconsistent Adam state")
    header.update(
        checkpoint_version=1, trainer=state, initialized=initialized, steps=steps
    )
    arrays = model.parameters
    for group in buffers:
        if len(group) != (len(shapes) if initialized else 0):
            raise ModelFileError("Incomplete optimizer state")
        arrays.extend(group)
    copies = 1 + len(buffers) if initialized else 1
    write_records(path, CHECKPOINT, header, arrays, shapes * copies)


def _data(
    model: Network,
    pair: tuple[ArrayLike, ArrayLike] | None,
    expected: str | None,
    name: str,
) -> tuple[FloatArray, FloatArray] | None:
    if pair is None and expected is None:
        return None
    if pair is not None and expected is not None:
        try:
            # A file controls the output width. Bound one-hot expansion of
            # class numbers before Network._data allocates the dense matrix.
            if model.loss.name == "categorical_crossentropy":
                labels = np.asarray(pair[1])
                indices = labels.ndim == 1 or (
                    labels.ndim == 2 and labels.shape[1] == 1
                )
                if indices and labels.size * model.layers[-1].units > 24_000_000:
                    raise ValueError("One-hot expansion exceeds 24 million values")
            converted = model._data(*pair)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ModelFileError(f"Invalid {name} data: {exc}") from exc
        if fingerprint(converted) == expected:
            return converted
    raise ModelFileError(f"The {name} data differs from the checkpoint.")


def _read(path: str | Path) -> tuple[Network, dict[str, Any]]:
    """Restore a network with its optimizer buffers, and return the header."""
    with read_records(path, CHECKPOINT) as (header, stream):
        integer(header["checkpoint_version"], "checkpoint version", 1, 2)
        model, shapes = _network(header, stream)
        validate(header["trainer"])
        initialized = header["initialized"]
        if type(initialized) is not bool:
            raise ModelFileError("Invalid optimizer initialization flag")
        opt = model.optimizer
        steps = header["steps"]
        if isinstance(opt, Adam):
            opt._t = integer(steps, "Adam step count")
            if (opt._t > 0) != initialized:
                raise ModelFileError("Inconsistent Adam step count")
        elif steps is not None:
            raise ModelFileError("Unexpected SGD step count")
        if initialized:
            for group in _buffers(model):
                group.extend(read_arrays(stream, shapes))
            if isinstance(opt, Adam) and any(np.any(v < 0) for v in opt._v):
                raise ModelFileError("Negative Adam second moment")
    return model, header


def read_metadata(path: str | Path) -> dict[str, object]:
    """Return a checkpoint's metadata after validating the entire file."""
    metadata: dict[str, object] = _read(path)[1]["metadata"]
    return metadata


def resume(
    path: str | Path,
    X: ArrayLike,
    y: ArrayLike,
    validation_data: tuple[ArrayLike, ArrayLike] | None,
    callbacks: Sequence[TrainingCallback],
    epochs: int | None,
) -> Trainer:
    """Restore a trainer with a fresh callback lifecycle."""
    model, header = _read(path)
    state = header["trainer"]
    history, early, rng = validate(state)
    completed = len(history.epochs)
    total = state["epochs"] if epochs is None else epochs
    if type(total) is not int or total < max(1, completed):
        raise ValueError(
            "epochs must be positive and at least the completed epoch count."
        )
    if history.stop_reason == "Completed all epochs" and total > completed:
        history.stop_reason = None
    elif history.stop_reason is None and total == completed:
        history.stop_reason = "Completed all epochs"
    training = _data(model, (X, y), state["training"], "training")
    assert training is not None
    validation = _data(model, validation_data, state["validation"], "validation")
    trainer = Trainer(
        model,
        *training,
        epochs=total,
        batch_size=state["batch_size"],
        validation_data=validation,
        callbacks=callbacks,
        early_stopping=early,
        clip_norm=state["clip_norm"],
        rng=rng,
    )
    trainer.history = history
    return trainer
