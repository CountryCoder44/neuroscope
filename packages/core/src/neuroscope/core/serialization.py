"""Bounded JSON and float64 NPY records for NeuroScope networks."""

import json
import math
from dataclasses import asdict
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from zlib import crc32

import numpy as np

from neuroscope.core.dense import Dense
from neuroscope.core.network import Network
from neuroscope.core.optimizers import SGD, Adam, Optimizer

_MAGIC = b"NSCOPE\n"
_HEADER = 1024**2
_LIMIT = 8_000_000
_MAX_FILE = 68 * 1024**2
_SETTINGS = {
    "SGD": ("learning_rate", "momentum"),
    "Adam": ("learning_rate", "beta1", "beta2", "epsilon"),
}


class ModelFileError(ValueError):
    """A model file or configuration is invalid or unsupported."""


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


def _check(array: np.ndarray[Any, Any], shape: tuple[int, ...]) -> None:
    if array.shape != shape or array.dtype != np.float64:
        raise ModelFileError(f"Expected float64 parameter with shape {shape}")
    if not np.isfinite(array).all():
        raise ModelFileError("Non-finite weights or biases")


def save(
    model: Network, path: str | Path, metadata: dict[str, object] | None = None
) -> None:
    """Validate and encode before replacing the destination atomically."""
    header = {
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
    _, shapes = _parse(header)
    line = json.dumps(header, allow_nan=False).encode() + b"\n"
    if len(line) > _HEADER:
        raise ModelFileError("JSON header exceeds 1 MiB")
    stream = BytesIO()
    stream.write(_MAGIC + line)
    for array, shape in zip(model.parameters, shapes, strict=True):
        _check(array, shape)
        np.save(stream, np.ascontiguousarray(array, dtype="<f8"), allow_pickle=False)
    stream.write(crc32(stream.getbuffer()).to_bytes(4, "little"))
    target = Path(path)
    pending = None
    try:
        with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            pending = Path(temp.name)
            temp.write(stream.getbuffer())
        pending.replace(target)
    except BaseException:
        if pending is not None:
            pending.unlink(missing_ok=True)
        raise


def _read(path: str | Path) -> tuple[Network, dict[str, object]]:
    try:
        with Path(path).open("rb") as source:
            data = source.read(_MAX_FILE + 1)
        if len(data) > _MAX_FILE or not data.startswith(_MAGIC):
            raise ModelFileError("Not a NeuroScope file or file exceeds size limit")
        if crc32(memoryview(data)[:-4]) != int.from_bytes(data[-4:], "little"):
            raise ModelFileError("Truncated or corrupt file (checksum mismatch)")
        stream = BytesIO(data)
        stream.seek(len(_MAGIC))
        line = stream.readline(_HEADER + 1)
        if len(line) > _HEADER or not line.endswith(b"\n"):
            raise ModelFileError("Missing or oversized JSON header")
        header = json.loads(line.decode())
        model, shapes = _parse(header)
        for i, shape in enumerate(shapes):
            # Compare before np.load so an attacker cannot dictate an allocation.
            expected = BytesIO()
            np.lib.format.write_array_header_1_0(
                expected, {"descr": "<f8", "fortran_order": False, "shape": shape}
            )
            start = stream.tell()
            if stream.read(expected.tell()) != expected.getvalue():
                raise ModelFileError(f"Expected float64 array {i} with shape {shape}")
            if stream.tell() + 8 * math.prod(shape) > len(data) - 4:
                raise ModelFileError(f"Truncated parameter array {i}")
            stream.seek(start)
            array = np.load(stream, allow_pickle=False).astype(np.float64, copy=False)
            _check(array, shape)
            (model.biases if i % 2 else model.weights).append(array)
        if stream.tell() != len(data) - 4:
            raise ModelFileError("Unexpected trailing model data")
        return model, header["metadata"]
    except ModelFileError:
        raise
    except KeyError as exc:
        raise ModelFileError(f"Missing model field {exc}") from exc
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        OverflowError,
        EOFError,
    ) as exc:
        raise ModelFileError(f"Invalid model file: {exc}") from exc


def load(path: str | Path) -> Network:
    """Read and validate a model without deserializing Python objects."""
    return _read(path)[0]


def read_metadata(path: str | Path) -> dict[str, object]:
    """Return user metadata after validating the entire model file."""
    return _read(path)[1]
