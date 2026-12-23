"""Check benchmark arithmetic, report coverage and privacy."""

import os
import subprocess
import sys
from pathlib import Path

from benchmarks.run import Summary, inconclusive, overhead, summarize


def test_summary_and_overhead() -> None:
    baseline = summarize([12, 8, 9, 11])
    assert baseline == Summary(10, 8, 12)
    assert baseline.spread == 4
    assert summarize([7, 1, 2]) == Summary(2, 1, 7)
    assert overhead(baseline, summarize([15, 14, 16])) == 50
    assert overhead(baseline, summarize([5, 4, 6])) == -50


def test_spread_compared_to_absolute_difference() -> None:
    wide = summarize([8, 10, 12])
    close = summarize([12, 13, 14])
    far = summarize([14, 15, 16])
    assert inconclusive(wide, close)
    assert inconclusive(close, wide)
    assert not inconclusive(wide, far)
    assert not inconclusive(far, wide)
    assert not inconclusive(wide, summarize([14, 14, 14]))


def test_quick_report(tmp_path: Path) -> None:
    output = tmp_path / "private-output.md"
    env = dict(
        os.environ,
        USERNAME="private-user",
        USER="private-user",
        COMPUTERNAME="private-host",
        HOSTNAME="private-host",
        NUMEXPR_NUM_THREADS=str(output),
        OMP_NUM_THREADS="1",
    )
    result = subprocess.run(
        [sys.executable, "benchmarks/run.py", "--quick", "--output", str(output)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    report = result.stdout
    assert output.read_text(encoding="utf-8") == report
    for secret in (
        "private-user",
        "private-host",
        output.name,
        str(Path.cwd()),
        str(Path.home()),
        "\\",
        "/",
    ):
        assert secret not in report
    for item in (
        "Date (UTC)",
        "Python ",
        "NumPy ",
        "OS ",
        "processor ",
        "OMP_NUM_THREADS=1",
        "7 rotating repeats",
        "bit for bit",
        "Median [min, max]",
        "Inconclusive",
    ):
        assert item in report
    sections = report.split("\n## ")
    assert len(sections) == 4
    for size, section in zip(("Small", "Medium", "Large"), sections[1:], strict=True):
        assert section.startswith(size)
        for item in (
            "ms per epoch",
            "| 0 |",
            "| 1 |",
            "| 10 |",
            "Overhead",
            "Observation",
            "Statistics",
            "Detectors",
            "highest median",
            "Extra peak KiB",
            "History released KiB",
            "Prediction",
            "| Enabled |",
            "| Disabled |",
        ):
            assert item in section
        assert section.count("%") == 3
