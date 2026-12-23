"""The only place that reads and writes Streamlit's session state."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from neuroscope.contracts import NeuronRef
from neuroscope.core import Network
from neuroscope.core.tables import Table
from neuroscope.monitor.ablation import AblationResult
from neuroscope.studio.config import HEALTHY, MonitorConfig, RunConfig, TableConfig
from neuroscope.studio.designs import Comparison
from neuroscope.studio.replay import Replay
from neuroscope.studio.session import TrainingSession

_SESSION, _RUNS, _SELECTED, _DISABLED = "session", "runs", "selected", "disabled"
_REPLAY, _PLAYING, _FRAME = "replay", "playing", "frame"
_MEASURED = "measured"


@dataclass(frozen=True, slots=True)
class SavedRun:
    """A finished or paused run kept for comparison."""

    name: str
    config: RunConfig
    epochs: int
    metrics: dict[str, float]
    val_loss: list[float]
    flagged: int


def session() -> TrainingSession:
    """Return the current run, creating the default one on first use."""
    if _SESSION not in st.session_state:
        return new_session(HEALTHY)
    current: TrainingSession = st.session_state[_SESSION]
    return current


def new_session(
    config: RunConfig,
    monitoring: MonitorConfig | None = None,
    network: Network | None = None,
) -> TrainingSession:
    """Replace the current run, using a saved network if one is given."""
    if monitoring is None:
        old: TrainingSession | None = st.session_state.get(_SESSION)
        monitoring = old.monitoring if old else MonitorConfig()
    return use_session(TrainingSession(config, monitoring, network))


def use_session(created: TrainingSession) -> TrainingSession:
    """Make this the current run."""
    st.session_state[_SESSION] = created
    st.session_state.pop("design_comparison", None)
    st.session_state[_SELECTED] = NeuronRef(0, 0)
    st.session_state[_DISABLED] = ()
    st.session_state.pop(_REPLAY, None)
    st.session_state.pop(_MEASURED, None)
    show_frame(0)
    set_playing(False)
    return created


def replay() -> Replay:
    """Return the current run's recording, prepared once and then reused."""
    run = session()
    cached: Replay | None = st.session_state.get(_REPLAY)
    if cached is None or not cached.is_current(run):
        cached = st.session_state[_REPLAY] = Replay(run)
    return cached


def frame() -> int:
    """Return the position of the recorded epoch being shown."""
    index: int = st.session_state.get(_FRAME, 0)
    return index


def show_frame(index: int) -> None:
    """Choose the recorded epoch to show, by position."""
    st.session_state[_FRAME] = index


def playing() -> bool:
    """Whether playback is moving by itself."""
    return bool(st.session_state.get(_PLAYING, False))


def set_playing(value: bool) -> None:
    """Start or pause playback."""
    st.session_state[_PLAYING] = value


def table() -> Table | None:
    """Return the user's own data, if the current run uses it."""
    data = session().config.data
    return data.table if isinstance(data, TableConfig) else None


def selected() -> NeuronRef:
    """Return the neuron being inspected."""
    ref: NeuronRef = st.session_state.get(_SELECTED, NeuronRef(0, 0))
    return ref


def select(ref: NeuronRef) -> None:
    """Choose the neuron to inspect."""
    st.session_state[_SELECTED] = ref


def disabled() -> tuple[NeuronRef, ...]:
    """Return the neurons chosen for ablation."""
    refs: tuple[NeuronRef, ...] = st.session_state.get(_DISABLED, ())
    return refs


def set_disabled(refs: tuple[NeuronRef, ...]) -> None:
    """Choose the neurons for ablation."""
    st.session_state[_DISABLED] = refs


def measured() -> list[AblationResult]:
    """Return the ablation of every neuron, unless training has moved on."""
    results: list[AblationResult]
    epoch, results = st.session_state.get(_MEASURED, (None, []))
    return results if epoch == session().trainer.epoch else []


def set_measured(results: list[AblationResult]) -> None:
    """Keep the ablation of every neuron at the current epoch."""
    st.session_state[_MEASURED] = session().trainer.epoch, results


def saved_runs() -> list[SavedRun]:
    """Return the mutable list of saved runs."""
    runs: list[SavedRun] = st.session_state.setdefault(_RUNS, [])
    return runs


def comparison() -> Comparison | None:
    """Forget trials if training or monitoring settings changed."""
    plan: Comparison | None = st.session_state.get("design_comparison")
    run = session()
    if plan and (plan.config != run.config or plan.monitoring != run.monitoring):
        st.session_state.pop("design_comparison")
        return None
    return plan


def compare(plan: Comparison) -> None:
    """Start a new set of trials."""
    st.session_state["design_comparison"] = plan
