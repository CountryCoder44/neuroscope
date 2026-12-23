# Status

**Version 0.1.0, unreleased.** Last verified 2026-12-22 on Windows 11, Python 3.12.

## Working

- Core, Monitor (including ablation), and Studio, as listed in the
  [changelog](CHANGELOG.md).
- Every Version 0.1 acceptance criterion. The measurable ones are automated in
  [test_acceptance.py](tests/end_to_end/test_acceptance.py). The Studio workflow was
  also run in Chrome by [browser tests](tests/browser/test_studio.py): train an example,
  click neurons, pause, save and open a checkpoint, play a recording, and train on a CSV
  file.

## Test results

| Check | Result |
| --- | --- |
| Core, Contracts, Monitor | 341 passed |
| Studio | 366 passed |
| Integration and acceptance | 25 passed |
| PyTorch adapter, with PyTorch 2.16 | 16 passed |
| Browser, in Chrome | 3 passed |
| MyPy (strict) and Ruff | No errors |

The same tests, except PyTorch, also pass on Python 3.11 with the oldest versions of the
dependencies that the packages accept.

The PyTorch adapter gave exactly the same gradients as PyTorch for 200 random networks.

The model file loader was also given about 60,000 randomly damaged files, with valid
checksums. Each was rejected with the documented error or loaded as a working model.

Checkpoints were tested with 221 random training runs, stopped and resumed at random
epochs. Each gave exactly the same parameters, optimizer state, and history as an
unbroken run.

| Demonstration | Result |
| --- | --- |
| XOR, seed 42 | 4 of 4 correct |
| Two Moons, seed 42 | 96.8% validation accuracy, 0 neurons flagged at the end |
| Dead neurons, seed 42 | 87.2% validation accuracy, 9 dead and 1 dominant neuron flagged |
| Iris, three classes, seed 42 | 30 of 30 validation samples correct |

On 10 other random Iris splits, validation accuracy ranged from 93.3% to 100%.

The other datasets, each trained for 100 epochs with seeds 0 to 9:

| Dataset | Result on validation data |
| --- | --- |
| Iris | 86.8% to 100% accuracy, 95.8% on average (38 samples) |
| Blobs | 100% accuracy every time |
| Spirals | 99.2% to 100% accuracy |
| Linear | Loss 1.6% to 3.6% of always predicting the mean |
| Sine | Loss 6.6% to 10.2% of always predicting the mean |

XOR depends on the starting weights: with an 8-neuron ReLU network and Adam, 19 of 20
seeds solved it.

## Known issues

- The Dockerfile and CI workflow have never been run (NS-403).
- Each refresh during training redraws four charts, so 100 epochs take several times
  longer in Studio than in Python.
- See also the limitations in the [README](README.md#limitations).

## Next

NS-403: run CI and the Docker image on GitHub. Then the steps in
[RELEASING.md](RELEASING.md).
