import numpy as np
import pytest

from neuroscope.core.tables import MAX_CLASSES, Table, TableError, read_csv


def lines(rows: int = 30, extra: str = "") -> bytes:
    body = "\n".join(
        f"{i},{i * 0.5},{'yes' if i % 3 else 'no'},{i % 4},{100 * i}"
        for i in range(rows)
    )
    return f"age,height,bought,group,price\n{body}\n{extra}".encode()


def test_classification() -> None:
    table = read_csv(lines(), "people.csv")
    assert (table.rows, table.name) == (30, "people.csv")
    data = table.dataset(["age", "height"], "bought")
    assert (data.task, data.class_names) == ("binary", ("no", "yes"))
    assert data.feature_names == ("age", "height")
    assert (len(data.X_train), len(data.X_val)) == (22, 8)
    np.testing.assert_allclose(data.X_train.mean(axis=0), 0, atol=1e-12)
    # Undo the scaling and check each row still has its own label.
    for X, y in ((data.X_train, data.y_train), (data.X_val, data.y_val)):
        age = np.rint(X[:, 0] * data.scale[0] + data.mean[0]).astype(int)
        np.testing.assert_array_equal(y[:, 0], (age % 3 != 0).astype(float))


def test_numbered_classes_are_in_numeric_order() -> None:
    body = "\n".join(f"{i},{[10, 9, 2][i % 3]}" for i in range(30))
    table = read_csv(f"x,y\n{body}".encode())
    assert table.dataset(["x"], "y").class_names == ("2", "9", "10")


def test_regression_target_is_scaled_from_training_rows() -> None:
    data = read_csv(lines()).dataset(["age"], "price", predict_number=True)
    assert (data.task, data.class_names, data.target_name) == (
        "regression",
        (),
        "price",
    )
    assert data.y_train.mean() == pytest.approx(0, abs=1e-12)
    assert data.y_train.std() == pytest.approx(1)
    age = data.X_val[:, 0] * data.scale[0] + data.mean[0]
    price = data.y_val[:, 0] * data.target_scale + data.target_mean
    np.testing.assert_allclose(price, 100 * age)


def test_same_choices_give_the_same_split() -> None:
    table = read_csv(lines())
    a, b, c = (table.dataset(["age"], "bought", seed=s) for s in (1, 1, 2))
    np.testing.assert_array_equal(a.X_train, b.X_train)
    assert not np.array_equal(a.X_train, c.X_train)


@pytest.mark.parametrize("delimiter", [";", "\t"])
def test_other_delimiters_quotes_and_line_endings(delimiter: str) -> None:
    body = "\r\n".join(f'"{i}"{delimiter}"a, b{i % 2}"' for i in range(25))
    text = f"\ufeffx{delimiter}label\r\n{body}\r\n\r\n"
    table = read_csv(text.encode())
    assert table.columns == ("x", "label")
    assert table.dataset(["x"], "label").class_names == ("a, b0", "a, b1")


def test_suggestions() -> None:
    table = read_csv(lines())
    assert table.numeric_columns() == ("age", "height", "group", "price")
    assert table.suggest_task("bought") == "binary"
    assert table.suggest_task("group") == "multiclass"
    assert table.suggest_task("price") == "regression"


def test_equality_depends_on_content_only() -> None:
    assert read_csv(lines(), "a.csv") == read_csv(lines(), "b.csv")
    assert hash(read_csv(lines(), "a.csv")) == hash(read_csv(lines(), "b.csv"))
    assert read_csv(lines()) != read_csv(lines(31))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (",1,yes,1,1", r"line 32: 'age' is empty"),
        ("NA,1,yes,1,1", r"line 32: 'age' is empty"),
        ("old,1,yes,1,1", r"line 32: 'age' is 'old', which is not a number"),
        ("inf,1,yes,1,1", r"line 32: 'age' is 'inf', which is not a number"),
        ("1_000,1,yes,1,1", r"'1_000', which is not a number"),
        ("1,1,,1,1", r"line 32: 'bought' is empty"),
        ("1,1,maybe,1,1", r"Only one row has 'bought' equal to 'maybe'"),
        ("a,1,yes,1,1\n" * 5, r"and 2 more"),
    ],
)
def test_bad_values_are_located(extra: str, message: str) -> None:
    with pytest.raises(TableError, match=message):
        read_csv(lines(extra=extra)).dataset(["age"], "bought")


def test_unused_columns_may_have_gaps() -> None:
    table = read_csv(lines(extra="1,,yes,1,1"))
    assert "height" not in table.numeric_columns()
    assert table.dataset(["age"], "bought").task == "binary"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "0 rows"),
        (b"x,y\n1,2\n", "1 rows"),
        (b"x\n1\n", "separated by commas"),
        (b"1,2\n" * 30, "must contain column names"),
        (b"x,x\n" + b"1,2\n" * 30, "Two columns are called 'x'"),
        (b"x,\n" + b"1,2\n" * 30, "needs a name"),
        (lines(extra="1,2"), "Line 32 has 2 values, but there are 5 columns"),
        (b"x,y\n" + b"1,2\n" * 20_001, "more than 20,000 rows"),
        (b"x" * 10_000_001, "larger than 10 MB"),
        ("x,é\n".encode("latin-1"), "not UTF-8"),
        (b"PK\x00\x00,\n", "not a text file"),
        (b'x,y\n"1,2\n' * 3, "cannot be read"),
    ],
    ids=lambda value: str(value)[:30],
)
def test_bad_files(data: bytes, message: str) -> None:
    with pytest.raises(TableError, match=message):
        read_csv(data)


@pytest.mark.parametrize(
    ("features", "target", "number", "message"),
    [
        ([], "bought", False, "from 1 to 16"),
        (["age", "age"], "bought", False, "only once"),
        (["nope"], "bought", False, "no column called 'nope'"),
        (["age"], "age", True, "cannot be a feature"),
        (["age"], "price", False, "has 30 different values"),
        (["age"], "bought", True, "not a number"),
    ],
)
def test_bad_choices(
    features: list[str], target: str, number: bool, message: str
) -> None:
    with pytest.raises(TableError, match=message):
        read_csv(lines()).dataset(features, target, predict_number=number)


def test_constant_columns() -> None:
    body = "\n".join(f"5,{i},{i % 2}" for i in range(30))
    table = read_csv(f"same,x,label\n{body}".encode())
    assert np.isfinite(table.dataset(["same", "x"], "label").X_val).all()
    with pytest.raises(TableError, match="is the same"):
        table.dataset(["x"], "same", predict_number=True)
    with pytest.raises(TableError, match="1 different values"):
        table.dataset(["x"], "same")


def test_rare_classes_are_refused_or_present_in_both_parts() -> None:
    rng = np.random.default_rng(0)
    used = 0
    for seed in range(200):
        labels = rng.choice(MAX_CLASSES, 40, p=[0.65, *[0.05] * 7])
        table = read_csv(
            b"x,y\n" + b"".join(f"{i},c{k}\n".encode() for i, k in enumerate(labels))
        )
        try:
            data = table.dataset(["x"], "y", seed=seed)
        except TableError:
            continue
        used += 1
        for part in (data.y_train, data.y_val):
            assert len(np.unique(part)) == len(data.class_names)
    assert used


def test_random_files_never_crash() -> None:
    rng = np.random.default_rng(0)
    pieces = [b"x", b"1", b",", b";", b"\t", b"\n", b"\r", b'"', b" ", b"\xff", b"nan"]
    base = lines()
    for _ in range(3000):
        data = bytearray(base)
        for _ in range(rng.integers(1, 6)):
            at = int(rng.integers(len(data)))
            data[at : at + int(rng.integers(3))] = pieces[rng.integers(len(pieces))]
        try:
            table: Table = read_csv(bytes(data))
            table.dataset(table.numeric_columns()[:2], table.columns[-1])
        except TableError:
            continue


@pytest.mark.parametrize(
    "data", [b"x" * 200_000 + b",b\n1,2", b"a,b\r1,2", b"\r\r"], ids=range(3)
)
def test_strange_first_lines_are_explained(data: bytes) -> None:
    with pytest.raises(TableError):
        read_csv(data)
