"""Immutable comparisons and portable exports."""

import csv
import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from neuroscope.contracts import NeuronRef


@dataclass(frozen=True, slots=True)
class AblationResult:
    """One joint intervention. Signed deltas are ablated minus baseline."""

    neurons: tuple[NeuronRef, ...]
    baseline_loss: float
    ablated_loss: float
    loss_delta: float
    baseline_accuracy: float | None
    ablated_accuracy: float | None
    accuracy_delta: float | None
    mean_absolute_prediction_change: float
    class_change_fraction: float | None
    baseline_confidence: float | None
    ablated_confidence: float | None
    confidence_delta: float | None
    warnings: tuple[str, ...]


def _row(result: AblationResult) -> dict[str, object]:
    row = asdict(result)
    row["neurons"] = [list(ref) for ref in result.neurons]
    for key, value in row.items():
        if isinstance(value, float) and not math.isfinite(value):
            row[key] = str(value)
    return row


def export_json(results: Iterable[AblationResult], path: str | Path) -> None:
    """Write strict JSON, spelling non-finite floats as strings."""
    Path(path).write_text(
        json.dumps([_row(r) for r in results], allow_nan=False, indent=2),
        encoding="utf-8",
    )


def export_csv(results: Iterable[AblationResult], path: str | Path) -> None:
    """Write one row per result with JSON arrays for neurons and warnings."""
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, [f.name for f in fields(AblationResult)])
        writer.writeheader()
        for result in results:
            row = _row(result)
            for key in ("neurons", "warnings"):
                row[key] = json.dumps(row[key])
            writer.writerow(row)
