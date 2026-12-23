"""Validation and lossless encoding for training state."""

from dataclasses import asdict
from hashlib import sha256
from struct import pack, unpack
from typing import Any

import numpy as np

from neuroscope.contracts import FloatArray
from neuroscope.core.serialization import ModelFileError, _number
from neuroscope.core.trainer import EarlyStopping, History, Trainer


def fingerprint(pair: tuple[FloatArray, FloatArray] | None) -> str | None:
    """Hash the shape and row-major float64 bytes of both converted arrays."""
    if pair is None:
        return None
    digest = sha256()
    for a in pair:
        digest.update(pack("<QQ", *a.shape))
        digest.update(np.ascontiguousarray(a, dtype="<f8").view(np.uint8))
    return digest.hexdigest()


def integer(value: Any, name: str, low: int = 0, high: int = 2**63) -> int:
    """Validate an integer before handing it to NumPy."""
    if type(value) is not int or not low <= value < high:
        raise ModelFileError(f"Invalid {name}")
    return value


def generator(state: dict[str, Any]) -> np.random.Generator:
    """Restore only the PCG64 state layout used by Core."""
    if state["bit_generator"] != "PCG64" or set(state) != {
        "bit_generator",
        "state",
        "has_uint32",
        "uinteger",
    }:
        raise ModelFileError("Expected a PCG64 generator state")
    inner = state["state"]
    if set(inner) != {"state", "inc"}:
        raise ModelFileError("Invalid PCG64 state")
    integer(inner["state"], "PCG64 state", high=2**128)
    if integer(inner["inc"], "PCG64 increment", high=2**128) % 2 != 1:
        raise ModelFileError("Expected an odd PCG64 increment")
    integer(state["has_uint32"], "PCG64 cache flag", high=2)
    integer(state["uinteger"], "PCG64 cached integer", high=2**32)
    rng = np.random.default_rng(0)
    rng.bit_generator.state = state
    return rng


def encode(trainer: Trainer) -> dict[str, Any]:
    """Keep metric bit patterns, including NaNs, out of JSON numbers."""
    early = trainer._early_stopping
    return {
        "epochs": trainer.epochs,
        "batch_size": trainer.batch_size,
        "clip_norm": trainer._clip_norm,
        "early_stopping": asdict(early) if early else None,
        "training": fingerprint((trainer.X, trainer.y)),
        "validation": fingerprint(trainer.validation_data),
        "rng": trainer._rng.bit_generator.state,
        "history": [
            {k: pack("<d", v).hex() for k, v in row.items()}
            for row in trainer.history.epochs
        ],
        "stop_reason": trainer.history.stop_reason,
    }


def _metric(value: Any) -> float:
    if not isinstance(value, str) or len(value) != 16:
        raise ModelFileError("Invalid history value")
    raw = bytes.fromhex(value)
    if len(raw) != 8:
        raise ModelFileError("Invalid history bytes")
    return float(unpack("<d", raw)[0])


def validate(
    state: dict[str, Any],
) -> tuple[History, EarlyStopping | None, np.random.Generator]:
    """Check the saved settings independently of caller-provided overrides."""
    total = integer(state["epochs"], "epochs", 1)
    integer(state["batch_size"], "batch_size", 1)
    if state["clip_norm"] is not None and _number(state["clip_norm"]) <= 0:
        raise ModelFileError("Invalid clip_norm")
    for name in ("training", "validation"):
        digest = state[name]
        if name == "validation" and digest is None:
            continue
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or len(bytes.fromhex(digest)) != 32
        ):
            raise ModelFileError(f"Invalid {name} fingerprint")
    early = None
    config = state["early_stopping"]
    if config is not None:
        metric = config["metric"]
        if not isinstance(metric, str) or (
            metric.startswith("val_") and state["validation"] is None
        ):
            raise ModelFileError("Invalid early stopping metric")
        early = EarlyStopping(
            integer(config["patience"], "patience"),
            _number(config["min_delta"]),
            metric,
        )
    rows = state["history"]
    reason = state["stop_reason"]
    if (
        not isinstance(rows, list)
        or len(rows) > total
        or (reason is not None and not isinstance(reason, str))
    ):
        raise ModelFileError("Invalid history or stop reason")
    if (reason == "Completed all epochs" and len(rows) != total) or (
        reason is None and len(rows) == total
    ):
        raise ModelFileError("Inconsistent completed epoch count")
    history = History(stop_reason=reason)
    for row in rows:
        if not isinstance(row, dict) or "loss" not in row:
            raise ModelFileError("Invalid epoch metrics")
        history.epochs.append({k: _metric(v) for k, v in row.items()})
    return history, early, generator(state["rng"])
