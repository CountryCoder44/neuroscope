# Choosing a dataset

Install the optional `neuroscope-core[datasets]` extra to use the loaders.
All examples run offline. Iris ships with scikit-learn.

```python
from neuroscope.core import Dense, Network
from neuroscope.core.datasets import load_dataset

data = load_dataset("iris", seed=42, validation_split=0.25)
model = Network(len(data.feature_names), seed=42)
model.add(Dense(16, "tanh"))
model.add(Dense(len(data.class_names), "softmax"))
model.compile("adam", "categorical_crossentropy", learning_rate=0.01)
model.fit(data.X_train, data.y_train, epochs=100)
print(model.evaluate(data.X_val, data.y_val))
```

See [the Iris example](../../examples/iris.py) for training with Monitor.

| Dataset names | Task | Output layer | Loss |
| --- | --- | --- | --- |
| xor, two_moons, circles | binary | `Dense(1, "sigmoid")` | `binary_crossentropy` |
| iris, blobs, spirals | multiclass | `Dense(3, "softmax")` | `categorical_crossentropy` |
| linear, sine | regression | `Dense(1, "linear")` | `mse` |

The corresponding name tuples are `DATASETS`, `MULTICLASS_DATASETS` and
`REGRESSION_DATASETS`. Each result provides `task`, ordered `feature_names`
and `class_names`. Regression has no class names. Features and targets are
float64 arrays with samples in rows. Targets always have one column.
For classification, that column holds zero-based indices into `class_names`.
Core converts multiclass labels to one-hot rows for training.

## Options and splitting

Defaults are `samples=500`, `noise=0.2`, `seed=42`, `validation_split=0.25`
and `normalize=True`. Generated samples require at least 10 rows. The seed
controls generation and splitting. The validation count rounds up, so
a quarter of Iris gives 38 validation rows and 112 training rows.
Classification splits preserve class proportions. Each class must fit
in both parts. Regression splits randomly without grouping by target.

With normalization, each feature becomes `(x - mean) / scale`. Both arrays
come from training rows alone. Using validation values to decide the scale
would let the model learn something about held-out inputs. The scale is the
population standard deviation, with 1 for a constant feature. Reuse
`data.mean` and `data.scale` for new inputs. Set `normalize=False` to get raw
features with zero means and unit scales recorded for the identity transform.

## What the rows represent

The formulas below use raw coordinates. For each noisy generator, `noise`
is the standard deviation of independent zero-mean Gaussian errors.
Use zero to remove the errors. Random sampling and splitting still apply.

- **xor** has the four binary input pairs. The target is 1 when the bits
  differ. It ignores all options and repeats the same four rows in both
  parts. Validation here measures memorization of the truth table.
- **two_moons** uses two half circles. For angles from 0 to pi, the arcs
  are `(cos(t), sin(t))` and `(1 - cos(t), 0.5 - sin(t))`. Noise affects
  each coordinate independently.
- **circles** samples concentric rings of radii 1 and 0.5 with coordinate
  noise. The outer ring has label 0 and the inner ring has label 1.
- **iris** contains 150 flowers, 50 each of setosa, versicolor and virginica.
  The four features are sepal length, sepal width, petal length and petal
  width in centimeters. It ignores `samples` and `noise`.
- **blobs** places three centers at `2 (cos(t), sin(t))`, where
  `t = 2 pi k / 3` for class k. Noise affects each coordinate independently.
  At zero noise every point sits at its class center.
- **spirals** draws radius r uniformly from 0.15 to 1. The angle is
  `2 pi k / 3 + pi r + error` for class k. Noise is measured in radians.
  Coordinates are `(r cos(t), r sin(t))` for that angle t. Both spirals
  and blobs cycle through labels 0, 1, 2 so counts differ by at most one.
- **linear** draws two independent uniform inputs from -1 to 1.
  The target is `2 x1 - x2 + 0.5 + error`.
- **sine** draws one uniform input from -pi to pi.
  The target is `sin(x) + error`, with x in radians.

Regression noise affects only the target. The clean linear signal ranges
from -2.5 to 3.5 and the sine signal from -1 to 1. These moderate ranges
let us keep targets in their original units. To check whether the model
learned the relationship, compare validation MSE with the MSE from always
predicting `data.y_train.mean()`.
