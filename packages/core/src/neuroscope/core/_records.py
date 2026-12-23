"""Shared bounded file framing and canonical NPY records."""

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from zlib import crc32

import numpy as np

from neuroscope.contracts import FloatArray

MODEL = b"NSCOPE\n"
CHECKPOINT = b"NSCHECKPOINT\n"
_HEADER = 1024**2


class ModelFileError(ValueError):
    """A model file or configuration is invalid or unsupported."""


def _check(array: np.ndarray[Any, Any], shape: tuple[int, ...]) -> None:
    if array.shape != shape or array.dtype != np.float64:
        raise ModelFileError(f"Expected float64 parameter with shape {shape}")
    if not np.isfinite(array).all():
        raise ModelFileError("Non-finite weights or biases")


def write_records(
    path: str | Path,
    magic: bytes,
    header: dict[str, Any],
    arrays: list[FloatArray],
    shapes: list[tuple[int, ...]],
) -> None:
    """Write validated records and atomically replace the destination."""
    line = json.dumps(header, allow_nan=False).encode() + b"\n"
    if len(line) > _HEADER:
        raise ModelFileError("JSON header exceeds 1 MiB")
    stream = BytesIO()
    stream.write(magic + line)
    for array, shape in zip(arrays, shapes, strict=True):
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


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ModelFileError("Non-finite JSON number")
    return value


@contextmanager
def read_records(
    path: str | Path, magic: bytes
) -> Iterator[tuple[dict[str, Any], BytesIO]]:
    """Bound and verify the file before decoding its contents."""
    limit = (196 if magic == CHECKPOINT else 68) * 1024**2
    try:
        with Path(path).open("rb") as source:
            prefix = source.readline(32)
            if prefix == MODEL and magic == CHECKPOINT:
                raise ModelFileError("This is a model. Use Network.load().")
            if prefix == CHECKPOINT and magic == MODEL:
                raise ModelFileError("This is a checkpoint. Use Trainer.resume().")
            if prefix != magic:
                raise ModelFileError("Not a NeuroScope file")
            size = source.seek(0, 2)
            if size > limit:
                raise ModelFileError("File exceeds size limit")
            source.seek(0)
            data = source.read(size)
        if crc32(memoryview(data)[:-4]) != int.from_bytes(data[-4:], "little"):
            raise ModelFileError("Truncated or corrupt file (checksum mismatch)")
        stream = BytesIO(data)
        stream.seek(len(magic))
        line = stream.readline(_HEADER + 1)
        if len(line) > _HEADER or not line.endswith(b"\n"):
            raise ModelFileError("Missing or oversized JSON header")
        header = json.loads(line.decode(), parse_constant=_finite, parse_float=_finite)
        if not isinstance(header, dict):
            raise ModelFileError("Expected a JSON object")
        yield header, stream
        if stream.tell() != len(data) - 4:
            raise ModelFileError("Unexpected trailing model data")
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
        AttributeError,
        IndexError,
    ) as exc:
        raise ModelFileError(f"Invalid model file: {exc}") from exc


def read_arrays(stream: BytesIO, shapes: list[tuple[int, ...]]) -> list[FloatArray]:
    """Match each exact NPY header before allowing NumPy to allocate."""
    end = stream.getbuffer().nbytes - 4
    arrays = []
    for i, shape in enumerate(shapes):
        # Compare before np.load so an attacker cannot dictate an allocation.
        expected = BytesIO()
        np.lib.format.write_array_header_1_0(
            expected, {"descr": "<f8", "fortran_order": False, "shape": shape}
        )
        start = stream.tell()
        if stream.read(expected.tell()) != expected.getvalue():
            raise ModelFileError(f"Expected float64 array {i} with shape {shape}")
        if stream.tell() + 8 * math.prod(shape) > end:
            raise ModelFileError(f"Truncated parameter array {i}")
        stream.seek(start)
        array = np.load(stream, allow_pickle=False).astype(np.float64, copy=False)
        _check(array, shape)
        arrays.append(array)
    return arrays
