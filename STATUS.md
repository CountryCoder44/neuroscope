# Status

**Version 0.1.0, unreleased.** Last verified 2026-12-22 on Windows 11, Python 3.12.

## Working

- Core, Monitor (including ablation), and Studio, as listed in the
  [changelog](CHANGELOG.md).
- Every Version 0.1 acceptance criterion. The measurable ones are automated in
  [test_acceptance.py](tests/end_to_end/test_acceptance.py). The Studio workflow was
  also checked by hand-written script in Chrome: load an example, start, pause, resume,
  click a neuron, read its explanation, and disable flagged neurons. Playback was checked
  the same way: play, pause, reach the end, and move the slider by keyboard.

## Test results

| Check | Result |
| --- | --- |
| Core, Contracts, Monitor | 298 passed |
| Studio | 245 passed |
| Integration and acceptance | 22 passed |
| MyPy (strict) and Ruff | No errors |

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
- Studio's browser check is not part of the test suite (NS-402).
- Each refresh during training redraws four charts, so 100 epochs take several times
  longer in Studio than in Python.
- See also the limitations in the [README](README.md#limitations).

## Next

NS-306, NS-310, NS-403, and NS-404 can start now, in parallel.
