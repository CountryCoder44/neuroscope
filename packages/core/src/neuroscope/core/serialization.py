"""Bounded JSON and float64 NPY records for NeuroScope networks."""

import math
from dataclasses import asdict
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import Any

from neuroscope.core._records import MODEL, read_arrays, read_records, write_records
from neuroscope.core._records import ModelFileError as ModelFileError
from neuroscope.core.dense import Dense
from neuroscope.core.network import Network
from neuroscope.core.optimizers import SGD, Adam, Optimizer

_LIMIT = 8_000_000
_SETTINGS = {
    "SGD": ("learning_rate", "momentum"),
    "Adam": ("learning_rate", "beta1", "beta2", "epsilon"),
}


def _number(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
    ):
        raise ModelFileError("Expected a finite number")
    return float(value)


def _metadata(value: Any, depth: int = 0) -> None:
    if depth > 64:
        raise ModelFileError("Metadata exceeds 64 levels")
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        for item in value.values():
            _metadata(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _metadata(item, depth + 1)
    elif value is not None and type(value) not in (str, int, bool, float):
        raise ModelFileError("Metadata must contain only JSON values and string keys")
    elif isinstance(value, float):
        _number(value)


def _compile_config(model: Network) -> dict[str, object] | None:
    try:
        opt = model.optimizer
    except RuntimeError:
        return None
    if type(opt) not in (SGD, Adam):
        raise ModelFileError("Only SGD and Adam optimizers can be saved")
    name = type(opt).__name__
    return {
        "loss": model.loss.name,
        "optimizer": name,
        "settings": {k: float(getattr(opt, k)) for k in _SETTINGS[name]},
    }


def _compile(model: Network, config: Any) -> None:
    if config is None:
        return
    name = config["optimizer"]
    settings = config["settings"]
    if (
        name not in _SETTINGS
        or not isinstance(settings, dict)
        or settings.keys() != set(_SETTINGS[name])
    ):
        raise ModelFileError("Unknown optimizer or invalid optimizer settings")
    args = {key: _number(v) for key, v in settings.items()}
    optimizer: Optimizer = SGD(**args) if name == "SGD" else Adam(**args)
    model.compile(optimizer, config["loss"])


def _parse(header: dict[str, Any]) -> tuple[Network, list[tuple[int, ...]]]:
    if type(header["format"]) is not int or header["format"] != 1:
        raise ModelFileError("Unsupported model format version")
    if not isinstance(header["core"], str) or not header["core"]:
        raise ModelFileError("Invalid Core version")
    if not isinstance(header["metadata"], dict):
        raise ModelFileError("Metadata must be a JSON object")
    _metadata(header["metadata"])
    inputs, seed, layers = header["input_size"], header["seed"], header["layers"]
    if type(inputs) is not int or not 1 <= inputs <= _LIMIT:
        raise ModelFileError("Invalid input_size")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ModelFileError("Invalid seed")
    if not isinstance(layers, list) or len(layers) > 1024:
        raise ModelFileError("Expected up to 1024 layers")
    model = Network(inputs, seed)
    shapes: list[tuple[int, ...]] = []
    count = 0
    for spec in layers:
        layer = Dense(
            spec["units"],
            spec["activation"],
            spec["initializer"],
            _number(spec["bias_init"]),
        )
        count += (inputs + 1) * layer.units
        if count > _LIMIT:
            raise ModelFileError("Model exceeds parameter limit")
        shapes.extend([(inputs, layer.units), (layer.units,)])
        inputs = layer.units
        model.layers.append(layer)
    _compile(model, header["compile"])
    return model, shapes


def _header(
    model: Network, metadata: dict[str, object] | None = None
) -> dict[str, Any]:
    return {
        "format": 1,
        "core": version("neuroscope-core"),
        "input_size": int(model.input_size),
        "seed": None if model.seed is None else int(model.seed),
        "layers": [
            dict(
                asdict(layer), units=int(layer.units), bias_init=float(layer.bias_init)
            )
            for layer in model.layers
        ],
        "compile": _compile_config(model),
        "metadata": {} if metadata is None else metadata,
    }


def save(
    model: Network, path: str | Path, metadata: dict[str, object] | None = None
) -> None:
    """Validate and encode before replacing the destination atomically."""
    header = _header(model, metadata)
    _, shapes = _parse(header)
    write_records(path, MODEL, header, model.parameters, shapes)


def _network(
    header: dict[str, Any], stream: BytesIO
) -> tuple[Network, list[tuple[int, ...]]]:
    model, shapes = _parse(header)
    arrays = read_arrays(stream, shapes)
    model.weights = arrays[::2]
    model.biases = arrays[1::2]
    return model, shapes


def _read(path: str | Path) -> tuple[Network, dict[str, object]]:
    with read_records(path, MODEL) as (header, stream):
        model, _ = _network(header, stream)
        return model, header["metadata"]


def load(path: str | Path) -> Network:
    """Read and validate a model without deserializing Python objects."""
    return _read(path)[0]


def read_metadata(path: str | Path) -> dict[str, object]:
    """Return user metadata after validating the entire model file."""
    return _read(path)[1]
