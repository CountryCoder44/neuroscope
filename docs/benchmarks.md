# What monitoring costs

Measured on 2026-12-23 (UTC) with [benchmarks/run.py](../benchmarks/README.md).
Other programs were using roughly a third of the processor at the time, so treat
the times as approximate.

- **Every epoch:** training takes about 3 to 4 times as long. That is 6 to 15 more
  milliseconds per epoch for these networks.
- **Every tenth epoch,** with `Monitor(interval=10)`: about 9% to 31% longer. Two of
  the three results are within the noise.
- **Detectors** cost the most, more than observing the network and computing
  statistics together.
- **Memory** grew by at most 4.6 MB over 30 epochs.
- Monitoring never changed the trained weights: they matched bit for bit.

These networks and datasets are small, so an epoch is only a few milliseconds long.
Diagnostics use at most 256 samples however large the training set is, so
their share shrinks as the data grows.

## Full report

- Date (UTC) 2026-12-23
- Python 3.12.10, NumPy 2.5.5
- OS Windows 11, processor Intel64 Family 6 Model 165 Stepping 3, GenuineIntel
- Thread settings `OMP_NUM_THREADS=unset`, `OPENBLAS_NUM_THREADS=unset`, `MKL_NUM_THREADS=unset`, `VECLIB_MAXIMUM_THREADS=unset`, `BLIS_NUM_THREADS=unset`, `NUMEXPR_NUM_THREADS=unset`
- Full XOR, seed 42, 256 rows, batch 32, 30 epochs, one warm-up and 7 rotating repeats
- Median [min, max]. Inconclusive if either range exceeds the median gap.
- Training interval 0 means Monitor off. Prediction disables one neuron per hidden layer in the Disabled variant.
- Isolated diagnostic operations exclude tracking and callback setup.
- Extra peak includes temporary allocations. History released measures retained snapshots cleared at the end, not a history-only allocation peak.
- Training parameters matched bit for bit across variants.

### Small (2-16-16-1)

#### Training by interval

| Variant | ms per epoch | Overhead |
|---|---:|---:|
| 0 | 2.38 [2.28, 2.68] | baseline |
| 1 | 8.46 [7.89, 9.24] | +255.53% |
| 10 | 2.88 [2.79, 3.36] | +21.17% (inconclusive) |

#### Monitor breakdown

| Diagnostic operation | µs per snapshot | vs highest median |
|---|---:|---|
| Observation | 377.80 [335.50, 608.90] | lower |
| Statistics | 1062.90 [990.60, 1174.10] | lower |
| Detectors | 4129.40 [3801.20, 4889.90] | highest median |

#### Memory

| Interval | Peak KiB | Extra peak KiB | History released KiB |
|---|---:|---:|---:|
| Off | 169.70 [169.70, 169.70] | baseline | - |
| 1 | 945.98 [940.60, 946.29] | +776.28 | 421.10 [421.10, 422.98] |
| 10 | 487.81 [487.54, 487.90] | +318.11 | 40.59 [40.59, 40.78] |

#### Prediction

| Variant | µs per batch of all rows | Overhead |
|---|---:|---:|
| Enabled | 62.76 [59.38, 74.92] | baseline |
| Disabled | 81.26 [73.17, 133.95] | +29.47% (inconclusive) |

### Medium (2-64-64-1)

#### Training by interval

| Variant | ms per epoch | Overhead |
|---|---:|---:|
| 0 | 3.31 [3.22, 3.71] | baseline |
| 1 | 12.95 [12.26, 15.45] | +291.56% |
| 10 | 4.34 [4.00, 4.55] | +31.27% |

#### Monitor breakdown

| Diagnostic operation | µs per snapshot | vs highest median |
|---|---:|---|
| Observation | 1389.20 [1219.50, 2074.80] | lower |
| Statistics | 1900.40 [1659.90, 2859.30] | lower |
| Detectors | 6731.20 [5478.90, 8636.40] | highest median |

#### Memory

| Interval | Peak KiB | Extra peak KiB | History released KiB |
|---|---:|---:|---:|
| Off | 617.58 [617.58, 617.58] | baseline | - |
| 1 | 2903.42 [2903.34, 2903.55] | +2285.85 | 917.23 [917.23, 917.23] |
| 10 | 1946.53 [1946.49, 1946.70] | +1328.96 | 89.71 [89.71, 89.71] |

#### Prediction

| Variant | µs per batch of all rows | Overhead |
|---|---:|---:|
| Enabled | 216.08 [186.87, 276.66] | baseline |
| Disabled | 278.86 [232.09, 307.33] | +29.05% (inconclusive) |

### Large (2-128-128-1)

#### Training by interval

| Variant | ms per epoch | Overhead |
|---|---:|---:|
| 0 | 7.19 [6.12, 7.99] | baseline |
| 1 | 22.02 [21.89, 23.59] | +206.20% |
| 10 | 7.87 [7.49, 8.60] | +9.44% (inconclusive) |

#### Monitor breakdown

| Diagnostic operation | µs per snapshot | vs highest median |
|---|---:|---|
| Observation | 2139.40 [1960.90, 2624.00] | lower |
| Statistics | 2868.30 [2689.60, 4242.10] | lower |
| Detectors | 9381.80 [7710.90, 12754.80] | highest median |

#### Memory

| Interval | Peak KiB | Extra peak KiB | History released KiB |
|---|---:|---:|---:|
| Off | 1228.08 [1228.08, 1228.08] | baseline | - |
| 1 | 5796.88 [5796.79, 5797.01] | +4568.80 | 1574.35 [1574.35, 1574.35] |
| 10 | 4170.56 [4170.51, 4170.64] | +2942.48 | 154.53 [154.53, 154.53] |

#### Prediction

| Variant | µs per batch of all rows | Overhead |
|---|---:|---:|
| Enabled | 473.35 [395.11, 567.71] | baseline |
| Disabled | 498.10 [436.79, 552.54] | +5.23% (inconclusive) |
