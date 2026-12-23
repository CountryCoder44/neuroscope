# Changelog

## 0.1.0 (unreleased)

First working version.

- Licensed under Apache 2.0.
- **Core:** dense networks in NumPy with five activations, softmax for three or more
  classes, three losses, SGD, momentum,
  Adam, early stopping, gradient clipping, eight datasets, training on your
  own [CSV files](docs/api/csv.md), safe model files, and exact training checkpoints.
- **Monitor:** statistics for every neuron, detection of dead, saturated, inactive,
  redundant, dominant, and unstable neurons, weight outliers, gradient problems, and numerical failures, recovery tracking, JSON and CSV export, ablation, and an optional
  [PyTorch adapter](docs/api/pytorch.md).
- **Studio:** building, training, replaying, inspecting, diagnosing, comparing designs, saving,
  resuming, and reopening networks, for built-in data or
  your own CSV file, to predict a class or a number.
