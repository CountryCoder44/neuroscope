"""Print a Markdown benchmark report and optionally save a copy."""

import argparse
import os
import platform
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.workloads import BATCH, REPEATS, SEED, Samples, Workload

THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@dataclass(frozen=True)
class Summary:
    """A measured median and full range."""

    middle: float
    low: float
    high: float

    @property
    def spread(self) -> float:
        """Return the range width."""
        return self.high - self.low

    def __str__(self) -> str:
        """Format a table cell."""
        return f"{self.middle:.2f} [{self.low:.2f}, {self.high:.2f}]"


def summarize(values: list[float]) -> Summary:
    """Summarize all repeats without dropping outliers."""
    return Summary(median(values), min(values), max(values))


def inconclusive(a: Summary, b: Summary) -> bool:
    """Flag differences smaller than either observed range."""
    return max(a.spread, b.spread) > abs(a.middle - b.middle)


def overhead(a: Summary, b: Summary) -> float:
    """Return percentage change from baseline a to variant b."""
    return 100 * (b.middle / a.middle - 1)


def _comparison(samples: Samples, unit: str) -> list[str]:
    base, *others = samples
    baseline = summarize(samples[base])
    lines = [
        f"| Variant | {unit} | Overhead |",
        "|---|---:|---:|",
        f"| {base} | {baseline} | baseline |",
    ]
    for label in others:
        result = summarize(samples[label])
        flag = " (inconclusive)" if inconclusive(baseline, result) else ""
        lines.append(
            f"| {label} | {result} | {overhead(baseline, result):+.2f}%{flag} |"
        )
    return lines


def _stages(samples: Samples) -> list[str]:
    results = {name: summarize(values) for name, values in samples.items()}
    top = max(results, key=lambda k: results[k].middle)
    lines = [
        "| Diagnostic operation | us per snapshot | vs highest median |",
        "|---|---:|---|",
    ]
    for name, result in results.items():
        status = (
            "highest median"
            if name == top
            else ("inconclusive" if inconclusive(result, results[top]) else "lower")
        )
        lines.append(f"| {name} | {result} | {status} |")
    return lines


def _memory(peaks: Samples, retained: Samples) -> list[str]:
    base = summarize(peaks["0"])
    lines = [
        "| Interval | Peak KiB | Extra peak KiB | History released KiB |",
        "|---|---:|---:|---:|",
        f"| Off | {base} | baseline | - |",
    ]
    for label, values in retained.items():
        result = summarize(peaks[label])
        flag = " (inconclusive)" if inconclusive(base, result) else ""
        lines.append(
            f"| {label} | {result} | {result.middle - base.middle:+.2f}{flag} "
            f"| {summarize(values)} |"
        )
    return lines


def _threads(key: str) -> str:
    value = os.getenv(key)
    if value is None:
        return "unset"
    return value if value.isascii() and value.isdecimal() else "non-numeric"


def report(quick: bool) -> str:
    """Collect all measurements in this process."""
    widths, rows, epochs = ((8, 24, 64), 32, 10) if quick else ((16, 64, 128), 256, 30)
    x = np.random.default_rng(SEED).normal(size=(rows, 2))
    y = (x.prod(axis=1, keepdims=True) < 0).astype(float)
    lines = [
        "# NeuroScope benchmarks",
        "",
        f"- Date (UTC) {datetime.now(UTC).date()}",
        f"- Python {platform.python_version()}, NumPy {np.__version__}",
        f"- OS {platform.system()} {platform.release()}, "
        f"processor {platform.processor() or platform.machine()}",
        "- Thread settings " + ", ".join(f"`{key}={_threads(key)}`" for key in THREADS),
        f"- {'Quick' if quick else 'Full'} XOR, seed {SEED}, {rows} rows, "
        f"batch {BATCH}, {epochs} epochs, one warm-up and {REPEATS} rotating repeats",
        "- Median [min, max]. Inconclusive if either range exceeds the median gap.",
        "- Training interval 0 means Monitor off. Prediction disables one neuron "
        "per hidden layer in the Disabled variant.",
        "- Isolated diagnostic operations exclude tracking and callback setup.",
        "- Extra peak includes temporary allocations. History released measures "
        "retained snapshots cleared at the end, not a history-only allocation peak.",
        "- Training parameters matched bit for bit across variants.",
        "",
    ]
    for size, width in zip(("Small", "Medium", "Large"), widths, strict=True):
        work = Workload(width, epochs, x, y)
        times, _ = work.training(False)
        stages, prediction = work.components()
        peaks, history = work.training(True)
        lines.extend(
            [
                f"## {size} (2-{width}-{width}-1)",
                "",
                "### Training by interval",
                "",
                *_comparison(times, "ms per epoch"),
                "",
                "### Monitor breakdown",
                "",
                *_stages(stages),
                "",
                "### Memory",
                "",
                *_memory(peaks, history),
                "",
                "### Prediction",
                "",
                *_comparison(prediction, "us per batch of all rows"),
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    """Run the selected workloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, metavar="FILE")
    args = parser.parse_args()
    result = report(args.quick)
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
