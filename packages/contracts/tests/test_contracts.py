import ast
from pathlib import Path

import neuroscope.contracts as contracts
from neuroscope.contracts import Anomaly, Callback, Severity, TrainingCallback


def test_callback_satisfies_protocol() -> None:
    assert isinstance(Callback(), TrainingCallback)


def test_severity_is_ordered() -> None:
    assert Severity.INFORMATIONAL < Severity.REVIEW < Severity.CRITICAL


def test_anomaly_is_active_until_recovered() -> None:
    fields = {
        "id": "a-1",
        "detector": "d",
        "severity": Severity.REVIEW,
        "layer": 0,
        "neuron": 1,
        "first_epoch": 1,
        "epoch": 5,
        "duration": 5,
        "observed": 1.0,
        "expected": "< 0.99",
        "threshold": 0.99,
        "explanation": "why",
    }
    assert Anomaly(**fields).active
    assert not Anomaly(**fields, recovered_epoch=6).active


def test_contracts_import_no_other_neuroscope_package() -> None:
    assert contracts.__file__ is not None
    for path in Path(contracts.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            module = getattr(node, "module", None) or ""
            if module.startswith("neuroscope"):
                assert module.startswith("neuroscope.contracts")
