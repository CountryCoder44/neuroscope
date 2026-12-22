# Agent guide

NeuroScope is three independently usable Python packages (Core, Monitor,
Studio) plus Contracts, the interfaces they share. Read this file and your
entry in [TASKS.md](TASKS.md) before starting. You should rarely need more.

## Set up your environment safely

`uv sync` deletes packages it does not recognise from whichever environment it
targets. If `UV_PROJECT_ENVIRONMENT` is set on your machine, that is another
project's environment. Always point it here first, in every new shell:

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$PWD\.venv"   # PowerShell
```
```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"   # bash
```

Then `uv sync`. Each worktree has its own `.venv`.

## Ownership

| Role | Owns |
| --- | --- |
| Lead | `packages/contracts`, root config, `docs/decisions`, `TASKS.md`, `STATUS.md` |
| 1 Core Engine | `packages/core`, `docs/mathematics` |
| 2 Monitoring | `packages/monitor`, `docs/diagnostics` |
| 3 Studio | `packages/studio` |
| 4 Quality | `tests`, `examples`, `benchmarks`, `.github`, remaining docs |

Edit only what you own or what your task lists. Report needs elsewhere.

## Dependency rules

- Contracts imports no other NeuroScope package.
- Core and Monitor import Contracts, never each other or Studio.
- Studio may import everything. Mathematics and diagnostics never live there.
- `neuroscope` is a namespace package: never add `src/neuroscope/__init__.py`.

`tests/integration/test_dependency_rules.py` enforces these rules.

## Changing a contract

Stop and propose the change in your completion report: the interface, the
reason, and who is affected. The lead makes the change and records it in
`docs/decisions`. To stay unblocked, develop against a local fake.

## Claiming and finishing a task

1. Take a `ready` task whose dependencies are `done`.
2. Work on branch `agent/<task-id>-<slug>` in its own worktree:
   `git worktree add .worktrees/<slug> -b agent/<task-id>-<slug>`
3. Commit on your branch. Do not merge, push, or edit `TASKS.md`; the lead
   updates it, which avoids conflicts.
4. Report: what changed, commands run with their real results, deviations,
   known limitations, and proposed contract changes.

## Code standards

- Python 3.11+, full annotations, docstrings on public items.
- Keep modules focused and under about 250 lines. Split by responsibility.
- Seed all randomness with `numpy.random.default_rng(seed)`.
- Never invent metrics or results. Never claim a check passed without running it.
- Core's mathematics uses NumPy only.

## Checks

```
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest packages/<yours>
uv run pytest
```

Behaviour changes need tests. Detectors need a fixture that triggers them and
a healthy one that does not.
