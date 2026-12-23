"""Moves networks between Studio and ``.nscope`` files."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from neuroscope.core import SGD, Network, read_metadata
from neuroscope.core.tables import Table
from neuroscope.studio.config import DataConfig, LayerConfig, RunConfig
from neuroscope.studio.session import TrainingSession
from neuroscope.studio.sources import Source
from neuroscope.studio.tasks import ALL_DATASETS

#: Where Studio keeps its settings within a model file's metadata.
_KEY = "neuroscope_studio"


@dataclass(frozen=True, slots=True)
class OpenedModel:
    """A network from a file, settings that match it, and a note for the user."""

    network: Network
    config: RunConfig
    note: str


def to_bytes(run: TrainingSession) -> bytes:
    """Encode the network with the settings needed to continue in Studio."""
    metadata: dict[str, object] = {_KEY: json.loads(run.config.to_json())}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.nscope"
        run.network.save(path, metadata)
        return path.read_bytes()


def from_bytes(data: bytes, table: Table | None = None) -> OpenedModel:
    """Decode a model file, raising ``ValueError`` if Studio cannot use it.

    The network itself decides the architecture and optimizer. Only the
    dataset, batch size, and epochs come from Studio's saved settings, so the
    two can never disagree. ``table`` is the user's own data, which a model
    trained on it needs, because files never contain it.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.nscope"
        path.write_bytes(data)
        network = Network.load(path)
        saved = read_metadata(path).get(_KEY)
    if saved is None:
        base = _default_config(network)
        note = (
            "Model opened. It has no saved dataset, so "
            f"{base.data.label} is being used."
        )
    else:
        base = RunConfig.from_json(json.dumps(saved), table)
        if not _fits(network, base.data):
            raise ValueError("Its layers do not match its saved dataset.")
        note = "Model opened."
    return OpenedModel(network, _matching_config(network, base), note)


def _fits(network: Network, data: Source) -> bool:
    """Whether a network has the inputs and output layer a dataset needs."""
    output = data.output
    return (
        bool(network.layers)
        and network.input_size == data.inputs
        and network.layers[-1].units == output.units
        and network.layers[-1].activation == output.activation
    )


def _default_config(network: Network) -> RunConfig:
    """Choose the first dataset that fits the network, preferring Two Moons."""
    for name in ("two_moons", *ALL_DATASETS):
        if _fits(network, DataConfig(name)):
            return RunConfig().with_data(DataConfig(name))
    raise ValueError(
        "None of Studio's datasets fits this network's inputs and output layer."
    )


def _matching_config(network: Network, base: RunConfig) -> RunConfig:
    """Describe the network in Studio's terms, or explain why that is impossible."""
    try:
        optimizer, loss = network.optimizer, network.loss
    except RuntimeError:
        network.compile(base.optimizer, base.loss, base.learning_rate)
        optimizer, loss = network.optimizer, network.loss
    if isinstance(optimizer, SGD):
        name = "momentum" if optimizer.momentum else "sgd"
    else:
        name = "adam"
    config = replace(
        base,
        hidden=tuple(
            LayerConfig(layer.units, layer.activation, layer.bias_init)
            for layer in network.layers[:-1]
        ),
        optimizer=name,
        loss=loss.name,
        learning_rate=optimizer.learning_rate,
        seed=base.seed if network.seed is None else network.seed,
    )
    if _settings(config.build()) != _settings(network):
        raise ValueError("Its optimizer uses custom settings that Studio cannot show.")
    return config


def _settings(network: Network) -> dict[str, object]:
    return {k: v for k, v in vars(network.optimizer).items() if not k.startswith("_")}
