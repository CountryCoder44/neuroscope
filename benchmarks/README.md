# NeuroScope benchmarks

From the repository root in the prepared environment, run

```sh
python benchmarks/run.py --quick
python benchmarks/run.py --output report.md
```

Both commands print Markdown. The optional output file receives the same report.
Use quick mode to check the setup. For comparisons, run full mode on a quiet
machine with consistent thread settings. The report lists environment overrides.
An unset variable leaves thread selection to the backend.

## Workloads

Both modes classify opposite signs of two seeded Gaussian inputs (continuous
XOR). Each network has two equally wide ReLU layers and a sigmoid output.
Training uses binary cross-entropy and SGD with learning rate 0.1.

| Mode | Hidden widths by size | Rows | Epochs |
|---|---|---:|---:|
| Quick | 8, 24, 64 | 32 | 10 |
| Full | 16, 64, 128 | 256 | 30 |

Every variant starts fresh with the same data, initialization and shuffle seed.
Training measures Trainer.run with perf_counter, including evaluation and all
callback work, divided by completed epochs. Setup and parameter checks are
outside the timer. The program aborts on incomplete training or a byte mismatch
in any final weight or bias against the unmonitored warm-up for that pass.

Interval 1 collects diagnostics every epoch. Interval 10 collects them every
tenth epoch. Both also inspect the initial model and receive batch events.
Quick mode has only one batch per epoch, so diagnostics can account for a
larger fraction of training time.

## Reading the tables

One warm-up per variant precedes seven measured rounds. Rotating the starting
variant distributes changes in machine load across variants. The median
reduces the influence of isolated delays. Brackets show the minimum and
maximum so those delays remain visible. Overhead is 100 times the ratio of
variant to baseline medians minus 100, computed before rounding. A comparison
is inconclusive when either range width exceeds the absolute median difference.
This is a noise warning, not a statistical significance test.

- **Monitor breakdown** replays the last interval-1 diagnostic on the same
  sample, using the preceding observation and recent snapshots. Observation
  includes gradients. Statistics cover all layers. Detectors include context
  creation and collecting findings. The highest median is compared with each
  other operation. These isolated times exclude anomaly tracking, history
  maintenance, batch checks and initialization, so they need not sum to the
  end-to-end overhead.
- **Memory** uses separate repeated runs with tracemalloc active only during
  training and history measurement. Extra peak subtracts the baseline median
  peak from the monitored median peak. It includes transient allocations.
  Neither mode evicts snapshots, so history holds the most snapshots at
  completion. Clearing it then measures the drop in live traced memory while
  the model and monitor remain alive. This excludes shared objects still in
  use. Tracemalloc cannot attribute a transient peak to history alone or
  capture every native allocation.
- **Prediction** uses all rows on the same trained model. Each repeat averages
  20 calls in microseconds per call. Disabled masks neuron zero in both hidden
  layers. Masking still computes dense products.
