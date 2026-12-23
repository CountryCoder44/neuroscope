# Tasks

The lead updates this file. To claim a task, follow [AGENTS.md](AGENTS.md).

## Open

| ID | Task | Owner | Priority | Depends on |
| --- | --- | --- | --- | --- |
| NS-306 | CSV import | Agent 3 | Medium | |
| NS-310 | Save and resume checkpoints in Studio | Agent 3 | Medium | |
| NS-405 | Compare network designs in Studio | Agent 3 | Medium | |
| NS-402 | Browser tests in CI | Agent 4 | Medium | |
| NS-403 | Run and verify the Docker image and CI | Agent 4 | High | |
| NS-404 | Benchmarks for training and monitoring overhead | Agent 4 | Medium | |
| NS-501 | PyTorch adapter as an optional extra | Agent 2 | Medium | |

## Acceptance criteria

Every task also needs tests, passing checks, and updated documentation.

- **NS-306** Rejects missing or non-numeric values with a helpful message.
- **NS-310** A run resumed in Studio matches one that never stopped.
- **NS-405** Designs are trained on the same data, and results come from real runs.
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
| NS-302 | Save and load models with weights | Codex |
| NS-303 | Softmax and categorical cross-entropy | Codex |
| NS-304 | Iris, synthetic, and regression datasets | Codex |
| NS-305 | Multi-class and regression support in Studio | Lead |
| NS-307 | Export ablation results from Studio | Lead |
| NS-308 | Training checkpoints that include optimizer state | Codex |
| NS-309 | Save and open models in Studio | Lead |
| NS-401 | Training playback and activation heatmaps | Lead |
