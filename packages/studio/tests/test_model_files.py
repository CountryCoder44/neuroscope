import json
from pathlib import Path

import numpy as np
import pytest

from neuroscope.core import SGD, Adam, Dense, Network
from neuroscope.core.optimizers import Optimizer
from neuroscope.studio import model_files
from neuroscope.studio.config import PRESETS, DataConfig, MonitorConfig, RunConfig
from neuroscope.studio.session import Status, TrainingSession


def file_bytes(network: Network, path: Path, saved: object = None) -> bytes:
    metadata = {} if saved is None else {"neuroscope_studio": saved}
    network.save(path / "m.nscope", metadata)
    return (path / "m.nscope").read_bytes()


def network(output: str = "sigmoid", units: int = 1, inputs: int = 2) -> Network:
    return Network(inputs, seed=5).add(Dense(4, "tanh")).add(Dense(units, output))


@pytest.mark.parametrize("name", PRESETS)
def test_round_trip_keeps_weights_settings_and_results(name: str) -> None:
    run = TrainingSession(PRESETS[name][1], MonitorConfig())
    run.start()
    run.advance(seconds=0.3)
    opened = model_files.from_bytes(model_files.to_bytes(run))
    assert opened.config == run.config
    for a, b in zip(opened.network.parameters, run.network.parameters, strict=True):
        np.testing.assert_array_equal(a, b)
    again = TrainingSession(opened.config, MonitorConfig(), opened.network)
    assert again.metrics == run.metrics


def test_opened_model_can_be_explored_before_training(tmp_path: Path) -> None:
    model = network()
    model.compile("adam")
    opened = model_files.from_bytes(file_bytes(model, tmp_path))
    assert "Two Moons" in opened.note
    run = TrainingSession(opened.config, MonitorConfig(), opened.network)
    assert run.status is Status.READY
    assert [s.epoch for s in run.monitor.history] == [0]
    run.start()
    run.advance(seconds=1e-9)
    assert [s.epoch for s in run.monitor.history] == [1]


def test_network_decides_when_saved_settings_disagree(tmp_path: Path) -> None:
    model = network()
    model.compile(SGD(0.05, momentum=0.9))
    saved = json.loads(RunConfig(data=DataConfig("circles"), epochs=7).to_json())
    config = model_files.from_bytes(file_bytes(model, tmp_path, saved)).config
    assert (config.data.name, config.epochs) == ("circles", 7)
    assert [(h.units, h.activation) for h in config.hidden] == [(4, "tanh")]
    assert (config.optimizer, config.learning_rate) == ("momentum", 0.05)


@pytest.mark.parametrize(
    "model", [network("tanh"), network(units=2), network(inputs=3), Network(2)]
)
def test_networks_studio_cannot_use(model: Network, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="None of Studio's datasets"):
        model_files.from_bytes(file_bytes(model, tmp_path))


@pytest.mark.parametrize(
    ("model", "loss", "name"),
    [
        (network("softmax", 3, 4), "categorical_crossentropy", "iris"),
        (network("softmax", 3), "categorical_crossentropy", "blobs"),
        (network("linear", 1, 1), "mse", "sine"),
        (network("linear"), "mse", "linear"),
    ],
)
def test_a_dataset_is_chosen_to_fit_the_network(
    model: Network, loss: str, name: str, tmp_path: Path
) -> None:
    uncompiled = model_files.from_bytes(file_bytes(model, tmp_path))
    assert (uncompiled.config.data.name, uncompiled.config.loss) == (name, loss)
    model.compile("adam", loss)
    opened = model_files.from_bytes(file_bytes(model, tmp_path))
    assert (opened.config.data.name, opened.config.loss) == (name, loss)
    TrainingSession(opened.config, MonitorConfig(), opened.network)


def test_layers_must_match_the_saved_dataset(tmp_path: Path) -> None:
    saved = json.loads(PRESETS["Iris"][1].to_json())
    with pytest.raises(ValueError, match="do not match its saved dataset"):
        model_files.from_bytes(file_bytes(network(), tmp_path, saved))


@pytest.mark.parametrize("optimizer", [SGD(0.1, 0.5), Adam(0.1, beta1=0.5)])
def test_custom_optimizer_settings_are_refused(
    optimizer: Optimizer, tmp_path: Path
) -> None:
    model = network()
    model.compile(optimizer)
    with pytest.raises(ValueError, match="custom settings"):
        model_files.from_bytes(file_bytes(model, tmp_path))


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("data", "samples", 10**9),
        ("data", "samples", "500"),
        ("data", "noise", float(10**6)),
        ("data", "name", ["two_moons"]),
        ("data", "surprise", 1),
        (None, "epochs", 10**9),
        (None, "batch_size", True),
        (None, "hidden", 3),
    ],
)
def test_hostile_settings_are_refused(
    section: str | None, key: str, value: object, tmp_path: Path
) -> None:
    saved = json.loads(RunConfig().to_json())
    (saved[section] if section else saved)[key] = value
    with pytest.raises(ValueError):
        model_files.from_bytes(file_bytes(network(), tmp_path, saved))


def test_damaged_file_is_refused() -> None:
    with pytest.raises(ValueError):
        model_files.from_bytes(b"not a model")
