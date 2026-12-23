"""Colors and shared chart styling.

Series colors were checked for contrast and color-vision deficiency against
``SURFACE``. Status colors are reserved for neuron health, and always appear
with a marker shape or label.
"""

from __future__ import annotations

from dataclasses import dataclass

import plotly.graph_objects as go

from neuroscope.contracts import HealthState, Severity
from neuroscope.monitor import NeuronHealth

BACKGROUND = "#0f1216"
SURFACE = "#161a20"
GRID = "#2a3038"
TEXT = "#e8eaed"
MUTED = "#9aa3ad"

BLUE = "#3987e5"
TEAL = "#199e70"
RED = "#e66767"
NEUTRAL = "#383838"

TRAINING, VALIDATION = BLUE, TEAL
#: Color and marker of each class. The colors alone are too close for some people.
CLASS_STYLES = (
    (RED, "circle"),
    (BLUE, "diamond"),
    (TEAL, "square"),
    ("#d28e05", "triangle-up"),
    ("#9887ef", "cross"),
    ("#e24d8b", "x"),
    ("#e76624", "star"),
    ("#0aac23", "triangle-down"),
)
POSITIVE, NEGATIVE = BLUE, RED
SEQUENTIAL = [[0.0, "#22303f"], [1.0, "#9ec5f4"]]
DIVERGING = [[0.0, RED], [0.5, NEUTRAL], [1.0, BLUE]]


@dataclass(frozen=True, slots=True)
class HealthStyle:
    """How a health state is drawn, without relying on color alone."""

    label: str
    color: str
    symbol: str
    icon: str


_STATES = {
    HealthState.HEALTHY: HealthStyle("Healthy", "#0aac23", "circle", "🟢"),
    HealthState.MONITORING: HealthStyle("Watching", BLUE, "diamond", "🔵"),
    HealthState.RECOVERED: HealthStyle("Recovered", BLUE, "circle", "🔵"),
    HealthState.INSUFFICIENT_DATA: HealthStyle(
        "Not enough data", "#7d8590", "square", "⚪"
    ),
}
_SEVERITIES = {
    Severity.INFORMATIONAL: HealthStyle("Informational", BLUE, "diamond", "🔵"),
    Severity.REVIEW: HealthStyle("Review", "#fbb315", "triangle-up", "🟡"),
    Severity.WARNING: HealthStyle("Warning", "#f18a59", "triangle-down", "🟠"),
    Severity.HIGH: HealthStyle("High", "#dc3c3d", "x", "🔴"),
    Severity.CRITICAL: HealthStyle("Critical", "#dc3c3d", "x", "🔴"),
}


def severity_style(severity: Severity) -> HealthStyle:
    """Return the style of an anomaly severity."""
    return _SEVERITIES[severity]


def health_style(health: NeuronHealth | None) -> HealthStyle:
    """Return the style of a neuron; ``None`` means it was never observed."""
    if health is None:
        return _STATES[HealthState.INSUFFICIENT_DATA]
    if health.severity is not None:
        return _SEVERITIES[health.severity]
    return _STATES[health.state]


def style(figure: go.Figure, title: str, height: int = 300) -> go.Figure:
    """Apply the shared layout to a figure."""
    figure.update_layout(
        title={"text": title, "font": {"size": 15, "color": TEXT}, "x": 0, "y": 0.97},
        height=height,
        margin={"l": 50, "r": 16, "t": 64, "b": 40},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"color": MUTED, "size": 12},
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
        hoverlabel={"bgcolor": BACKGROUND, "font": {"color": TEXT}},
    )
    axis = {"gridcolor": GRID, "zeroline": False, "linecolor": GRID}
    figure.update_xaxes(**axis)
    figure.update_yaxes(**axis)
    return figure
