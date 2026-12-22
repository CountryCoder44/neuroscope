# Saving and loading a network

```python
from neuroscope.core import Adam, Dense, Network, read_metadata

model = Network(2, seed=42).add(Dense(4, "tanh")).add(Dense(1, "sigmoid"))
model.compile(Adam(learning_rate=0.002))
X = [[0.0, 1.0], [1.0, 0.0]]
y = [1.0, 0.0]
model.fit(X, y, epochs=5)
model.save("model.nscope", metadata={"features": ["height", "width"]})

restored = Network.load("model.nscope")
print(read_metadata("model.nscope")["features"])
print(restored.predict(X))
print(restored.predict(X, disabled={0: [1]}))
print(restored.inspect(X, y).loss)
restored.fit(X, y)
```

Paths can be strings or pathlib paths. The filename is used exactly as given.
Metadata is an optional dictionary with string keys and JSON values (including
nested lists and dictionaries, finite numbers, booleans and null). Convert NumPy
scalars to Python numbers first. `read_metadata` validates the complete file
and returns an empty dictionary if you supplied no metadata.

## What survives a round trip?

A dense layer computes an activation of X @ W + b. Reproducing that calculation
requires the same activation and every learned value in W and b. Binary float64
arrays preserve the bits, including signed zeros. The seed alone would only
help reproduce initialization. With the same inputs and numerical environment
you can compare predictions byte for byte before training again.

The file preserves the input size, seed, ordered layer configurations (units,
activation, initializer and initial bias), weights and biases. An uncompiled
network stays uncompiled. A compiled one restores its loss and a fresh SGD
(learning rate and momentum) or Adam (learning rate, both betas and epsilon).
Custom optimizers, including subclasses, are rejected.

This is a model snapshot. A training checkpoint would also need the current
training position, random generator states and optimizer history. SGD uses
previous velocity in its next update. Adam uses running gradient averages and
a step counter. Those start fresh on load, so further training can follow a
different path. Data, preprocessing, callbacks and training history are omitted.
Record feature order and preprocessing details in metadata if needed.

## Format version 1

1. The ASCII signature `NSCOPE` followed by a line feed.
2. One UTF-8 JSON line with `format`, writer version `core`, `input_size`,
   `seed`, `layers`, `compile` (null or loss, optimizer and settings), and
   `metadata`. The format number controls compatibility.
3. Consecutive NumPy NPY records in W0, b0, W1, b1 order and so on. Each has
   a canonical NumPy v1.0 header and C-order little-endian float64 data.
   For d inputs and u units the shapes are (d, u) and (u,).
4. A four-byte little-endian CRC32 of all preceding bytes. This detects
   accidental damage. Anyone changing the file can recompute the checksum,
   so it gives no proof of authorship.

## Handling damaged or untrusted files

Catch `neuroscope.core.ModelFileError` for load failures. The reader limits
files to 68 MiB, JSON lines to 1 MiB, metadata nesting to 64 levels, layers
to 1,024, and both input width and total parameter count to 8 million.
It calculates expected array shapes and checks headers and available bytes
before loading parameters. The implementation buffers the file in memory.

Python pickle can instruct a reader to call functions while rebuilding an
object. Even an innocent-looking NumPy object array can carry a pickle.
Core accepts only known numeric headers, reads with `allow_pickle=False`
and selects built-in components from known names. A file cannot supply a
Python class to import.

Both saving and loading reject NaN and infinite parameters. Investigate
unstable training before exporting. Saving writes a temporary file in the
destination directory and replaces the destination only after the write
and close succeed. A failed write leaves the previous model available.
