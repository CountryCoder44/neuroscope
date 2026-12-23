"""Plot the range of validation losses measured for each network."""

import plotly.graph_objects as go

from neuroscope.studio import theme
from neuroscope.studio.designs import Spread


def validation(losses: dict[str, Spread]) -> go.Figure:
    """Show medians with asymmetric bars reaching the lowest and highest loss."""
    values = list(losses.values())
    figure = go.Figure()
    figure.add_scatter(
        y=list(losses),
        x=[v.middle for v in values],
        mode="markers",
        marker={"size": 10, "color": theme.VALIDATION},
        error_x=dict(
            type="data",
            symmetric=False,
            array=[v.high - v.middle for v in values],
            arrayminus=[v.middle - v.low for v in values],
        ),
    )
    figure.update_yaxes(automargin=True, autorange="reversed")
    return theme.style(figure, "Validation loss · lower is better")
