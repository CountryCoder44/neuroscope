"""Reads CSV files into datasets, explaining anything that cannot be used.

Needs scikit-learn: install ``neuroscope-core[datasets]``.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import PurePath

import numpy as np

from neuroscope.contracts import FloatArray
from neuroscope.core.preparation import Dataset, Task, prepare

MAX_BYTES = 10_000_000
MAX_ROWS = 20_000
MIN_ROWS = 20
MAX_COLUMNS = 200
MAX_FEATURES = 16
MAX_CLASSES = 8
_MISSING = {"", "na", "n/a", "nan", "null", "none", "?", "-"}


class TableError(ValueError):
    """A table, or the choice of columns, cannot be used for training."""


@dataclass(frozen=True, slots=True)
class Table:
    """The text of a CSV file, by column. Tables with the same content are equal."""

    name: str = field(compare=False)
    columns: tuple[str, ...]
    digest: str
    cells: dict[str, tuple[str, ...]] = field(compare=False, repr=False)
    lines: tuple[int, ...] = field(compare=False, repr=False)

    @property
    def rows(self) -> int:
        """The number of data rows."""
        return len(self.lines)

    def numeric_columns(self) -> tuple[str, ...]:
        """Return the columns in which every value is a usable number."""
        return tuple(
            c
            for c in self.columns
            if all(_number(v) is not None for v in self.cells[c])
        )

    def suggest_task(self, target: str) -> Task:
        """Guess whether a column holds classes or a number to predict."""
        distinct = set(self.cells[target])
        if len(distinct) > MAX_CLASSES and target in self.numeric_columns():
            return "regression"
        return "binary" if len(distinct) == 2 else "multiclass"

    def class_names(self, target: str) -> tuple[str, ...]:
        """Return the classes in a column: numbers in order, then other text."""
        self._check_filled(target)
        names = Counter(self.cells[target])
        if not 2 <= len(names) <= MAX_CLASSES:
            raise TableError(
                f"{target!r} has {len(names)} different values. Classes need from 2 "
                f"to {MAX_CLASSES}; to predict a number, choose that instead."
            )
        rare = [n for n, count in names.items() if count < 2]
        if rare:
            raise TableError(
                f"Only one row has {target!r} equal to {rare[0]!r}. Every class needs "
                "rows for both training and validation."
            )
        return tuple(sorted(names, key=_class_order))

    def dataset(
        self,
        features: Sequence[str],
        target: str,
        *,
        predict_number: bool = False,
        seed: int = 42,
        validation_split: float = 0.25,
        normalize: bool = True,
    ) -> Dataset:
        """Split into training and validation data, scaled using training rows.

        With ``predict_number`` the target is standardized too, so a squared
        error of 1 is about what always predicting the average would give.
        """
        if not 1 <= len(features) <= MAX_FEATURES:
            raise TableError(f"Choose from 1 to {MAX_FEATURES} feature columns.")
        if len(set(features)) < len(features):
            raise TableError("Each feature column can be used only once.")
        for column in (*features, target):
            if column not in self.columns:
                raise TableError(f"There is no column called {column!r}.")
        if target in features:
            raise TableError(f"{target!r} is the target, so it cannot be a feature.")
        if not 0 < validation_split < 1:
            raise TableError("validation_split must be between 0 and 1.")
        X = np.column_stack([self._numbers(c) for c in features])
        classes: tuple[str, ...] = ()
        if predict_number:
            y = self._numbers(target)
            if np.ptp(y) == 0:
                raise TableError(f"Every value of {target!r} is the same.")
        else:
            classes = self.class_names(target)
            numbers = {name: float(i) for i, name in enumerate(classes)}
            y = np.array([numbers[v] for v in self.cells[target]])
        task: Task = "binary" if len(classes) == 2 else "multiclass"
        try:
            data = prepare(
                self.name,
                X,
                y,
                task="regression" if predict_number else task,
                feature_names=tuple(features),
                class_names=classes,
                seed=seed,
                validation_split=validation_split,
                normalize=normalize,
                target_name=target,
                scale_target=predict_number,
            )
        except ValueError as error:
            raise TableError(f"These rows cannot be split. {error}") from error
        for part in (data.y_train, data.y_val):
            if classes and len(np.unique(part)) < len(classes):
                raise TableError(
                    "Some class is too rare to appear in both training and "
                    "validation. Add rows or change the validation share."
                )
        return data

    def _check_filled(self, column: str) -> None:
        self._report(
            f"line {line}: {column!r} is empty"
            for line, value in zip(self.lines, self.cells[column], strict=True)
            if value.lower() in _MISSING
        )

    def _numbers(self, column: str) -> FloatArray:
        self._check_filled(column)
        values = [_number(v) for v in self.cells[column]]
        self._report(
            f"line {line}: {column!r} is {text[:40]!r}, which is not a number"
            for line, text, value in zip(
                self.lines, self.cells[column], values, strict=True
            )
            if value is None
        )
        return np.array(values, dtype=np.float64)

    @staticmethod
    def _report(problems: Iterable[str]) -> None:
        found = list(problems)
        if found:
            more = f", and {len(found) - 3} more" if len(found) > 3 else ""
            raise TableError(f"Cannot use this data. {'; '.join(found[:3])}{more}.")


def read_csv(data: bytes, name: str = "table.csv") -> Table:
    """Read a CSV file whose first row names the columns.

    Commas, semicolons, and tabs are recognized. Nothing is guessed or filled
    in: missing values and text are reported when a column is used.
    """
    if len(data) > MAX_BYTES:
        raise TableError(f"The file is larger than {MAX_BYTES // 10**6} MB.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise TableError("The file is not UTF-8 text. Save it as CSV UTF-8.") from error
    if "\0" in text:
        raise TableError("This is not a text file.")
    first = re.split(r"[\r\n]", text.lstrip("\r\n"), maxsplit=1)[0]
    try:
        delimiter = max(
            ",;\t", key=lambda d: len(next(csv.reader([first], delimiter=d), []))
        )
    except csv.Error as error:
        raise TableError(f"The first row cannot be read: {error}.") from error
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    header: list[str] = []
    rows: list[list[str]] = []
    lines: list[int] = []
    try:
        for raw in reader:
            row = [value.strip() for value in raw]
            if not any(row):
                continue
            if not header:
                header = row
                _check_header(header)
                continue
            if len(row) != len(header):
                raise TableError(
                    f"Line {reader.line_num} has {len(row)} values, but there are "
                    f"{len(header)} columns."
                )
            rows.append(row)
            lines.append(reader.line_num)
            if len(rows) > MAX_ROWS:
                raise TableError(f"The file has more than {MAX_ROWS:,} rows.")
    except csv.Error as error:
        raise TableError(f"Line {reader.line_num} cannot be read: {error}.") from error
    if len(rows) < MIN_ROWS:
        raise TableError(
            f"The file has {len(rows)} rows. At least {MIN_ROWS} are needed."
        )
    return Table(
        name=PurePath(name).name[:80],
        columns=tuple(header),
        digest=sha256(repr((header, rows)).encode()).hexdigest(),
        cells=dict(zip(header, map(tuple, zip(*rows, strict=True)), strict=True)),
        lines=tuple(lines),
    )


def _check_header(header: list[str]) -> None:
    if not 2 <= len(header) <= MAX_COLUMNS:
        raise TableError(
            f"Found {len(header)} column(s). From 2 to {MAX_COLUMNS} are needed, "
            "separated by commas, semicolons, or tabs."
        )
    if all(_number(name) is not None for name in header):
        raise TableError("The first row must contain column names, not numbers.")
    for name, count in Counter(header).items():
        if not name:
            raise TableError("Every column needs a name in the first row.")
        if count > 1:
            raise TableError(f"Two columns are called {name!r}.")
        if len(name) > 60:
            raise TableError(f"Column names can have 60 characters: {name[:40]!r}...")


def _number(text: str) -> float | None:
    if "_" in text:  # Python would accept 1_000.
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) and abs(value) < 1e100 else None


def _class_order(name: str) -> tuple[bool, float, str]:
    value = _number(name)
    return value is None, value or 0.0, name
