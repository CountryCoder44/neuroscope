"""Exercise real files and deliberately malformed records."""

import json
from io import BytesIO
from pathlib import Path
from typing import Any
from zlib import crc32

import numpy as np
import pytest

from neuroscope.core import SGD, Adam, Dense, ModelFileError, Network, read_metadata
from neuroscope.core.optimizers import Optimizer

X = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Y = np.array([1.0, 0.0, 1.0])


def _network() -> Network:
    return (
        Network(2, seed=32).add(Dense(3, "tanh", "he", -0.2)).add(Dense(1, "sigmoid"))
    )


@pytest.mark.parametrize("optimizer", [SGD(0.03, 0.6), Adam(0.02, 0.8, 0.92, 1e-6)])
def test_round_trip(tmp_path: Path, optimizer: Optimizer) -> None:
    model = _network()
    model.compile(optimizer)
    model.fit(X, Y, epochs=3)
    path = tmp_path / "model.nscope"
    meta: dict[str, object] = {"notes": ["hello", None, True, 3.5, {"trial": 1}]}
    model.save(path, metadata=meta)
    assert read_metadata(path) == meta
    loaded = Network.load(path)
    assert (loaded.input_size, loaded.seed, loaded.layers) == (2, 32, model.layers)
    assert loaded.loss.name == model.loss.name
    assert type(loaded.optimizer) is type(optimizer)
    for name, value in vars(optimizer).items():
        if not name.startswith("_"):
            assert getattr(loaded.optimizer, name) == value
    for a, b in zip(loaded.parameters, model.parameters, strict=True):
        assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())
    for mask in [None, {0: [0, 2]}]:
        assert (
            loaded.predict(X, disabled=mask).tobytes()
            == model.predict(X, disabled=mask).tobytes()
        )
    assert loaded.inspect(X, Y).loss == model.inspect(X, Y).loss
    before = loaded.predict(X).tobytes()
    loaded.fit(X, Y)
    model.fit(X, Y)
    assert loaded.predict(X).tobytes() != before
    assert loaded.predict(X).tobytes() != model.predict(X).tobytes()


def test_uncompiled(tmp_path: Path) -> None:
    path = tmp_path / "net"
    model = Network(2).add(Dense(1))
    model.save(path)
    loaded = Network.load(path)
    assert loaded.seed is None and read_metadata(path) == {}
    assert loaded.predict(X).tobytes() == model.predict(X).tobytes()
    with pytest.raises(RuntimeError, match="compile"):
        loaded.fit(X, Y)
    loaded.compile(loss="mse")
    loaded.save(path)
    assert Network.load(path).loss.name == "mse"


def test_save_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Custom(SGD):
        pass

    model = _network()
    path = tmp_path / "net"
    model.save(path)
    original = path.read_bytes()
    model.compile(Custom())
    with pytest.raises(ModelFileError, match="SGD and Adam"):
        model.save(path)
    model.compile()
    for value in [np.nan, np.inf, object(), (1, 2), {1: 2}]:
        with pytest.raises(ModelFileError):
            model.save(path, metadata={"invalid": value})
    model.weights[0][0, 0] = np.nan
    with pytest.raises(ModelFileError, match="Non-finite"):
        model.save(path)
    assert path.read_bytes() == original

    def fail(source: Path, target: Path) -> None:
        assert source.parent == target.parent == tmp_path
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        _network().save(path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def _parts(path: Path) -> tuple[dict[str, Any], bytes]:
    _network().save(path)
    magic, line, arrays = path.read_bytes()[:-4].split(b"\n", 2)
    header = json.loads(line)
    assert magic == b"NSCOPE" and header["format"] == 1 and header["core"]
    return header, arrays


def _rewrite(path: Path, header: dict[str, Any], arrays: bytes) -> None:
    body = b"NSCOPE\n" + json.dumps(header).encode() + b"\n" + arrays
    path.write_bytes(body + crc32(body).to_bytes(4, "little"))


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("format", 2, "version"),
        ("input_size", True, "input_size"),
        ("units", 10**50, "limit"),
        ("activation", "made_up", "activation"),
        ("initializer", "bad", "initializer"),
        ("seed", -1, "seed"),
        ("compile", {"optimizer": "unknown", "settings": {}}, "optimizer"),
    ],
)
def test_bad_fields(tmp_path: Path, key: str, value: object, message: str) -> None:
    path = tmp_path / "net"
    header, arrays = _parts(path)
    target = header if key in header else header["layers"][0]
    target[key] = value
    _rewrite(path, header, arrays)
    with pytest.raises(ModelFileError, match=message):
        Network.load(path)
    del target[key]
    _rewrite(path, header, arrays)
    with pytest.raises(ModelFileError, match=key):
        Network.load(path)


def test_corruption(tmp_path: Path) -> None:
    path = tmp_path / "net"
    header, arrays = _parts(path)
    valid = path.read_bytes()
    for data in [b"other", valid[:-10], valid[:-5] + b"x" + valid[-4:]]:
        path.write_bytes(data)
        with pytest.raises(ModelFileError):
            Network.load(path)
    for data in [arrays[:-1], arrays + b"x"]:
        _rewrite(path, header, data)
        with pytest.raises(ModelFileError):
            Network.load(path)


def test_invalid_arrays(tmp_path: Path) -> None:
    path = tmp_path / "net"
    header, arrays = _parts(path)
    marker = tmp_path / "executed"

    class Payload:
        def __reduce__(self) -> tuple[object, tuple[Path]]:
            return Path.touch, (marker,)

    for bad in [
        np.zeros((3, 2)),
        np.zeros((2, 3), dtype=np.float32),
        np.full((2, 3), np.inf),
        np.full((2, 3), np.nan),
        np.full((2, 3), Payload(), dtype=object),
    ]:
        stream = BytesIO()
        np.save(stream, bad, allow_pickle=True)
        _rewrite(path, header, stream.getvalue() + arrays)
        with pytest.raises(ModelFileError, match=r"float64|Non-finite"):
            Network.load(path)
        assert not marker.exists()
