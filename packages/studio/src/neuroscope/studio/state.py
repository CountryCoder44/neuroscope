"""The only place that reads and writes Streamlit's session state."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from neuroscope.contracts import NeuronRef
from neuroscope.core import Network
from neuroscope.studio.config import HEALTHY, MonitorConfig, RunConfig
from neuroscope.studio.session import TrainingSession

_SESSION, _RUNS, _SELECTED, _DISABLED = "session", "runs", "selected", "disabled"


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
    created = TrainingSession(config, monitoring, network)
    st.session_state[_SESSION] = created
    st.session_state[_SELECTED] = NeuronRef(0, 0)
    st.session_state[_DISABLED] = ()
    return created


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


def saved_runs() -> list[SavedRun]:
    """Return the mutable list of saved runs."""
    runs: list[SavedRun] = st.session_state.setdefault(_RUNS, [])
    return runs
