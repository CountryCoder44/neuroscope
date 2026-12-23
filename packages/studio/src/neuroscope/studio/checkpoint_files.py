"""Moves unfinished runs between Studio and ``.nscheckpoint`` files."""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import replace
from pathlib import Path

from neuroscope.core import Trainer
from neuroscope.core.checkpoints import read_metadata
from neuroscope.core.tables import Table
from neuroscope.studio.config import MonitorConfig, RunConfig
from neuroscope.studio.model_files import KEY, fits, matching_config
from neuroscope.studio.session import TrainingSession

_SECONDS = "training_seconds"


def to_bytes(run: TrainingSession) -> bytes:
    """Encode everything needed to continue training exactly."""
    metadata: dict[str, object] = {
        KEY: json.loads(run.config.to_json()),
        _SECONDS: run.training_seconds,
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "run.nscheckpoint"
        run.trainer.save_checkpoint(path, metadata)
        return path.read_bytes()


def from_bytes(
    data: bytes, monitoring: MonitorConfig, table: Table | None = None
) -> TrainingSession:
    """Restore a paused run, raising ``ValueError`` if Studio cannot use it.

    The new run's Monitor and recording begin at the restored epoch. ``table``
    is the user's own data, for runs that use it.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "run.nscheckpoint"
        path.write_bytes(data)
        metadata = read_metadata(path)
        if KEY not in metadata:
            raise ValueError(
                "It was not saved by Studio, so its data is unknown. Continue it from "
                "Python with Trainer.resume()."
            )
        config = RunConfig.from_json(json.dumps(metadata[KEY]), table)
        dataset = config.data.load()
        trainer = Trainer.resume(
            path,
            dataset.X_train,
            dataset.y_train,
            validation_data=(dataset.X_val, dataset.y_val),
        )
    if not fits(trainer.network, config.data):
        raise ValueError("Its layers do not match its saved dataset.")
    config = replace(
        matching_config(trainer.network, config),
        epochs=trainer.epochs,
        batch_size=trainer.batch_size,
    )
    run = TrainingSession(config, monitoring, trainer=trainer)
    seconds = metadata.get(_SECONDS)
    if isinstance(seconds, int | float) and math.isfinite(seconds) and seconds >= 0:
        run.training_seconds = float(seconds)
    return run
