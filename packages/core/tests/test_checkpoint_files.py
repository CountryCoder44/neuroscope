"""Malformed and deliberately modified checkpoints."""

import json
from io import BytesIO
from pathlib import Path
from typing import Any
from zlib import crc32

import numpy as np
import pytest

from neuroscope.core import Dense, ModelFileError, Network, Trainer

X = np.eye(2)
Y = np.array([1.0, 0.0])


def _save(path: Path) -> Trainer:
    net = Network(2, seed=3).add(Dense(1, "sigmoid"))
    net.compile("adam")
    t = net.trainer(X, Y, epochs=4)
    t.run_epoch()
    t.save_checkpoint(path)
    return t


def _write(path: Path, body: bytes) -> None:
    path.write_bytes(body + crc32(body).to_bytes(4, "little"))


def test_wrong_reader(tmp_path: Path) -> None:
    path = tmp_path / "snap"
    t = _save(path)
    with pytest.raises(ModelFileError, match=r"Trainer\.resume"):
        Network.load(path)
    t.network.save(path)
    with pytest.raises(ModelFileError, match=r"Network\.load"):
        Trainer.resume(path, X, Y)


def test_bad_records(tmp_path: Path) -> None:
    path = tmp_path / "snap"
    _save(path)
    full = path.read_bytes()
    magic, line, arrays = full[:-4].split(b"\n", 2)
    assert b"(2, 1)" in arrays
    for damaged in [
        arrays[:-1],
        arrays + b"extra",
        arrays.replace(b"(2, 1)", b"(1, 2)"),
        arrays.replace(b"<f8", b"|O8"),
        arrays[:-8] + np.array([np.inf]).tobytes(),
    ]:
        _write(path, b"\n".join([magic, line, damaged]))
        with pytest.raises(ModelFileError):
            Trainer.resume(path, X, Y)
    for raw in [b"garbage", full[:-1], full[:-5] + b"xxxxx"]:
        path.write_bytes(raw)
        with pytest.raises(ModelFileError):
            Trainer.resume(path, X, Y)


@pytest.mark.parametrize(
    "key,value",
    [
        ("format", 9),
        ("checkpoint_version", 0),
        ("steps", -1),
        ("steps", True),
        ("initialized", False),
        ("trainer.rng.bit_generator", "Philox"),
        ("trainer.rng.state.inc", 2),
        ("trainer.rng.state.state", 2**128),
        ("trainer.rng.has_uint32", 2),
        ("trainer.rng.uinteger", -1),
        ("trainer.epochs", 0),
        ("trainer.clip_norm", np.inf),
        ("trainer.batch_size", -1),
        ("trainer.history", [{"loss": "not hex"}]),
        ("trainer.training", None),
        ("input_size", 10**30),
    ],
)
def test_bad_header(tmp_path: Path, key: str, value: Any) -> None:
    path = tmp_path / "snap"
    _save(path)
    magic, line, arrays = path.read_bytes()[:-4].split(b"\n", 2)
    header = json.loads(line)
    target = header
    *parts, field = key.split(".")
    for part in parts:
        target = target[part]
    target[field] = value
    _write(path, b"\n".join([magic, json.dumps(header).encode(), arrays]))
    with pytest.raises(ModelFileError):
        Trainer.resume(path, X, Y)


def test_seeded_mutations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "snap"
    _save(path)
    original = path.read_bytes()[:-4]
    rng = np.random.default_rng(43)

    def source(_path: Path, _mode: str) -> BytesIO:
        return BytesIO(payload)

    monkeypatch.setattr(Path, "open", source)
    rejected = 0
    for _ in range(3000):
        body = bytearray(original)
        body[rng.integers(len(body))] ^= int(rng.integers(1, 256))
        payload = bytes(body) + crc32(body).to_bytes(4, "little")
        try:
            Trainer.resume(path, X, Y)
        except ModelFileError:
            rejected += 1
    # A changed finite weight with a recomputed CRC is a valid file.
    assert rejected > 1000


def test_failure_history(tmp_path: Path) -> None:
    path = tmp_path / "snap"
    t = _save(path)
    t.history.epochs[0].update(loss=np.nan, accuracy=np.inf, extra=-np.inf)
    t.stop("Non-finite values")
    t.save_checkpoint(path)
    line = path.read_bytes().split(b"\n", 2)[1]
    assert b"NaN" not in line and b"Infinity" not in line
    restored = Trainer.resume(path, X, Y, epochs=10)
    assert restored.finished
    assert restored.history.stop_reason == t.history.stop_reason
    for key, value in t.history.epochs[0].items():
        assert (
            np.float64(value).tobytes()
            == np.float64(restored.history[key][0]).tobytes()
        )


def test_failed_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "snap"
    t = _save(path)
    old = path.read_bytes()
    t.run_epoch()

    def fail(source: Path, target: Path) -> None:
        raise OSError("unavailable")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError):
        t.save_checkpoint(path)
    assert path.read_bytes() == old
    assert list(tmp_path.iterdir()) == [path]
