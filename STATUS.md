# Status

**Version 0.1.0, unreleased.** Last verified 2026-12-22 on Windows 11, Python 3.12.

## Working

- Core, Monitor (including ablation), and Studio, as listed in the
  [changelog](CHANGELOG.md).
- Every Version 0.1 acceptance criterion. The measurable ones are automated in
  [test_acceptance.py](tests/end_to_end/test_acceptance.py). The Studio workflow was
  also checked by hand-written script in Chrome: load an example, start, pause, resume,
  click a neuron, read its explanation, and disable flagged neurons.

## Test results

| Check | Result |
| --- | --- |
| Core, Contracts, Monitor | 99 passed |
| Studio | 43 passed |
| Integration and acceptance | 16 passed |
| MyPy (strict) and Ruff | No errors |

| Demonstration | Result |
| --- | --- |
| XOR, seed 42 | 4 of 4 correct |
| Two Moons, seed 42 | 96.8% validation accuracy, 0 neurons flagged at the end |
| Dead neurons, seed 42 | 87.2% validation accuracy, 9 neurons flagged |

XOR depends on the starting weights: with an 8-neuron ReLU network and Adam, 19 of 20
seeds solved it.

## Known issues

- The Dockerfile and CI workflow have never been run (NS-403).
- Studio's browser check is not part of the test suite (NS-402).
- Each refresh during training redraws four charts, so 100 epochs take several times
  longer in Studio than in Python.
- See also the limitations in the [README](README.md#limitations).

## Next

1. NS-204, so that detectors can use history. It unblocks NS-203 and NS-205.
2. NS-201 and NS-202, NS-302 and NS-303, and NS-403 can all start now, in parallel.
3. The project owner needs to choose a license before publishing.
