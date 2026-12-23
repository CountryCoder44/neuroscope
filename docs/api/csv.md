# Training on your own data

Any table with named columns works, such as a CSV file exported from a
spreadsheet. Your file stays on your computer.

## In Studio

On the **Datasets** page, choose **Your own CSV file** and open it. Pick the
column to predict, whether it is a class or a number, and the features to
learn from. **Use this data** then starts a new network with the right output
layer.

Saved models and configurations contain the file's name, the chosen columns,
and a fingerprint of its content, but never its rows. To open one again, first
use the same file on the Datasets page.

## In Python

```python
from pathlib import Path

from neuroscope.core import Dense, Network
from neuroscope.core.tables import read_csv

table = read_csv(Path("houses.csv").read_bytes(), "houses.csv")
data = table.dataset(["size", "rooms"], "price", predict_number=True, seed=42)

model = Network(2, seed=42).add(Dense(16, "relu")).add(Dense(1, "linear"))
model.compile("adam", "mse", learning_rate=0.01)
model.fit(
    data.X_train,
    data.y_train,
    epochs=100,
    validation_data=(data.X_val, data.y_val),
)
prices = model.predict(data.X_val) * data.target_scale + data.target_mean
```

`numeric_columns()` lists the columns that can be features. Leave out
`predict_number` to predict a class. Class numbers follow `data.class_names`.

## What is accepted

| | Limit |
| --- | --- |
| Format | UTF-8 text with a header row, separated by commas, semicolons, or tabs |
| Size | 10 MB, 20 to 20,000 rows, 200 columns |
| Features | 1 to 16 columns containing only numbers |
| Classes | 2 to 8 different values |

Nothing is guessed or filled in. A gap or a word in a chosen feature is an
error that names the line and column. Text columns cannot be features.

## Scaling

- Features are normalized using the training rows only, unless you turn it off.
- A number to predict is always scaled, using the training rows only. A loss of
  1 is then about what always predicting the average would give. The last line
  of the example converts predictions back.

Before trusting a good result, check that no feature gives the answer away, such
as a price in dollars used to predict the same price in euros.
