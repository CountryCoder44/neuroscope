# Contributing

1. Install NeuroScope as described in the [README](README.md#install), including the
   `UV_PROJECT_ENVIRONMENT` step.
2. Choose an open task in [TASKS.md](TASKS.md), or open an issue first.
3. Work on a branch and add tests for changes in behaviour.
4. Run the checks listed in [AGENTS.md](AGENTS.md#checks).
5. In your pull request, explain what changed and why, and include the check results.

Contributions are accepted under the [Apache 2.0 license](LICENSE).

Mathematical changes need a finite-difference test. New detectors need one example
that triggers them and a healthy one that does not.
