"""Export of diagnostics to JSON and CSV."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from neuroscope.contracts import Anomaly
from neuroscope.monitor.statistics import STATISTICS, NetworkSnapshot

FORMAT_VERSION = 1


def neuron_rows(snapshots: Iterable[NetworkSnapshot]) -> Iterator[dict[str, Any]]:
    """Yield one flat record per neuron per epoch."""
    for snapshot in snapshots:
        for layer in snapshot.layers:
            for j in range(layer.info.units):
                yield {
                    "epoch": snapshot.epoch,
                    "layer": layer.info.index,
                    "neuron": j,
                    "activation": layer.info.activation,
                    **layer.neuron(j),
                }


def export(
    path: str | Path,
    snapshots: Iterable[NetworkSnapshot],
    anomalies: Iterable[Anomaly],
) -> None:
    """Write diagnostics; the suffix chooses the format.

    ``.json`` contains metrics, neuron statistics, and anomalies. ``.csv``
    contains neuron statistics only. Unavailable and non-finite numbers are
    written as ``null`` in JSON, which has no representation for them.
    """
    path, snapshots = Path(path), list(snapshots)
    if path.suffix == ".csv":
        columns = ["epoch", "layer", "neuron", "activation", *STATISTICS]
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, columns)
            writer.writeheader()
            writer.writerows(neuron_rows(snapshots))
    elif path.suffix == ".json":
        document = {
            "format_version": FORMAT_VERSION,
            "epochs": [{"epoch": s.epoch, **s.metrics} for s in snapshots],
            "neurons": list(neuron_rows(snapshots)),
            "anomalies": [
                asdict(a) | {"severity": a.severity.name, "active": a.active}
                for a in anomalies
            ],
        }
        text = json.dumps(_finite(document), indent=1, allow_nan=False)
        path.write_text(text, encoding="utf-8")
    else:
        raise ValueError("Export path must end in .json or .csv.")


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    return value
