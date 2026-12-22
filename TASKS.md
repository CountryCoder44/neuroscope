# Tasks

The lead updates this file. To claim a task, follow [AGENTS.md](AGENTS.md).

## Open

| ID | Task | Owner | Priority | Depends on |
| --- | --- | --- | --- | --- |
| NS-302 | Save and load models with weights (built, in review) | Codex | High | |
| NS-309 | Save and load models in Studio (in progress) | Lead | High | NS-302 |
| NS-303 | Softmax and categorical cross-entropy (in progress) | Codex | High | |
| NS-304 | Iris, synthetic, and regression datasets | Agent 1 | Medium | NS-303 |
| NS-305 | Multi-class and regression support in Studio | Agent 3 | Medium | NS-304 |
| NS-306 | CSV import | Agent 3 | Medium | NS-305 |
| NS-307 | Export ablation results from Studio | Agent 3 | Low | |
| NS-308 | Training checkpoints that include optimizer state | Agent 1 | Medium | NS-302 |
| NS-401 | Training playback and activation heatmaps | Agent 3 | Medium | |
| NS-402 | Browser tests in CI | Agent 4 | Medium | |
| NS-403 | Run and verify the Docker image and CI | Agent 4 | High | |
| NS-404 | Benchmarks for training and monitoring overhead | Agent 4 | Medium | |
| NS-501 | PyTorch adapter as an optional extra | Agent 2 | Medium | |

## Acceptance criteria

Every task also needs tests, passing checks, and updated documentation.

- **NS-302** `save` and `Network.load` give bit-identical predictions. Files have a
  version. Loading never executes code (`allow_pickle=False`), and corrupt files give
  a clear error.
- **NS-309** A saved model can be reopened, inspected, and tested. Bad files give a clear
  message and leave the current run untouched.
- **NS-303** Gradients match finite differences, including for large inputs.
- **NS-304** Scaling is fitted on training rows only. Results are reproducible.
- **NS-305** Every page works for each task type, or explains why it does not apply.
- **NS-306** Rejects missing or non-numeric values with a helpful message.
- **NS-307** JSON and CSV match the results on screen.
- **NS-308** Resuming gives exactly the same result as training without a break.
- **NS-401** Moves through recorded epochs without retraining.
- **NS-402** Starts Studio, trains the dead-neuron example, and selects a neuron.
- **NS-403** The image builds and serves Studio. CI passes on Windows and Linux.
- **NS-404** Results state the machine and versions used.
- **NS-501** Implements `InspectableModel`. Monitor still installs without PyTorch.

## Done

| ID | Task | Owner |
| --- | --- | --- |
| NS-101 | Workspace, contracts, and agent rules | Lead |
| NS-102 | NumPy engine, optimizers, and trainer | Agent 1 |
| NS-103 | Statistics, tracker, three detectors, exports | Agent 2 |
| NS-104 | Studio | Agent 3 |
| NS-105 | Tests, examples, and documentation | Agent 4 |
| NS-301 | Neuron ablation | Codex |
| NS-201 to NS-205 | Seven more detectors, and history for detectors | Lead |
