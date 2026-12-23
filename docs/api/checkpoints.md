# Resuming training exactly

Use a checkpoint when you want the next mini-batch update to be the same
after restarting Python. Use a [model file](model-files.md) to share a
network for prediction or to begin a new training run.

```python
from neuroscope.core import Dense, Network
from neuroscope.core.datasets import load_dataset

data = load_dataset("iris", seed=42)
model = Network(4, seed=42).add(Dense(16, "tanh")).add(Dense(3, "softmax"))
model.compile("adam", "categorical_crossentropy", learning_rate=0.01)
trainer = model.trainer(
    data.X_train,
    data.y_train,
    epochs=100,
    batch_size=32,
    validation_data=(data.X_val, data.y_val),
)
for _ in range(40):
    trainer.run_epoch()
trainer.save_checkpoint("iris.nscheckpoint")
```

After restarting, recreate the same rows and preprocessing.

```python
from neuroscope.core import Trainer
from neuroscope.core.datasets import load_dataset

data = load_dataset("iris", seed=42)
trainer = Trainer.resume(
    "iris.nscheckpoint",
    data.X_train,
    data.y_train,
    validation_data=(data.X_val, data.y_val),
)
history = trainer.run()
model = trainer.network
```

Save before the first epoch, after any completed call to `run_epoch()`, or
after training finishes. For a pause, simply stop calling `run_epoch()`.
Calling `stop()` records a terminal decision. Saving inside an epoch,
including from an epoch callback, raises `RuntimeError`.

## What happens on resume?

- The default total is the saved total. Passing `epochs=150` sets the new
  total to 150. From epoch 40 this leaves 110 epochs. The total must be
  a positive integer at least as large as the completed count.
- A run at its requested total can continue with a larger total.
  Early stopping, numerical failure, a manual stop and a callback stop
  stay final. Inspect `trainer.history.stop_reason` to see why.
- The restored network includes the architecture, seed, parameters, loss,
  optimizer configuration and optimizer buffers. The trainer keeps the
  shuffling generator state, batch size, clipping norm, complete epoch
  metrics and early stopping settings. Early stopping evaluates the full
  history, including epochs before the pause.
- The file excludes the data, preprocessing code and callback state.
  Training and validation each have a SHA-256 fingerprint of the shapes
  and row-major float64 bytes of features and targets after Core conversion.
  Equivalent class numbers and one-hot targets match. A different split,
  row order or missing validation set prevents resume. Keep data unchanged
  during training and supply the same numerical environment for bitwise
  comparisons.
- Supply new callbacks with `callbacks=[...]`. They receive `on_train_begin`
  when training actually restarts. After saving epoch 40, the next epoch
  event is 41. A new Monitor starts its own diagnostic history. If a
  callback influences training, reproduce that behavior separately.

## In Studio

**Save checkpoint** on the Dashboard saves a run that has trained for at least
one epoch, and **Open file** brings it back paused at that epoch. The
remaining epochs give exactly the same weights and metrics as a run that never
stopped. Diagnostics and playback are not part of the file, so they start again
from the epoch where the run was resumed. A condition that was flagged before
can take a few epochs to be flagged again.

Studio only opens checkpoints it saved, because the file must say which data to
use. From Python, `save_checkpoint(path, metadata={...})` stores any JSON data
of your own, and `neuroscope.core.checkpoints.read_metadata(path)` returns it.

## Why weights and a seed are insufficient

Consider one weight w initialized to 1 and two single-example batches
with targets 0 and 2. Use half squared error, whose gradient is w minus
the target. With learning rate 0.1 and momentum 0.5, each step computes
`velocity = 0.5 * velocity - 0.1 * gradient`, then adds velocity to w.

| Target | Gradient | New velocity | New weight |
| --- | ---: | ---: | ---: |
| 0 | 1 | -0.10 | 0.90 |
| 2 | -1.10 | 0.06 | 0.96 |

Resetting velocity after the first update gives 1.01 instead of 0.96.
Reversing the two targets gives 1.04. Each update changes the point at
which the next gradient is measured. The original seed recreates the
first shuffle, while the saved generator state recreates the next one.
Adam also needs its first and second moments and the step count used
for bias correction. [The momentum test](../../packages/core/tests/test_checkpoints.py)
checks all three results.

## Checkpoint format version 1

The file begins with ASCII `NSCHECKPOINT` and a line feed. A strict UTF-8
JSON line contains the model configuration, checkpoint version, trainer
state, PCG64 state including its cached integer, optimizer initialization
flag and Adam step count. History values use 16 hexadecimal digits encoding
eight little-endian float64 bytes. This preserves NaN and infinities in
failed runs without invalid JSON numbers. Parameters and optimizer buffers
must remain finite.

Canonical little-endian float64 NPY records follow in parameter order
(W0, b0, W1, b1 and so on), then the same order for SGD velocities or
Adam's first and second moments if initialized. The final four bytes
hold a little-endian CRC32 of everything before them. CRC32 catches
accidental damage but cannot authenticate a file.

The reader limits files to 196 MiB, JSON including history to 1 MiB,
layers to 1,024 and parameters to 8 million. Expanding supplied class
numbers into one-hot rows on resume is limited to 24 million entries per
split. Larger targets can be supplied as existing one-hot arrays.
Only built-in SGD and Adam and Core's PCG64 generator are supported.
Loading checks array headers before allocation and disables pickle.
Invalid files raise `ModelFileError`. Saving replaces the destination
only after a temporary file in the same directory has closed successfully.
