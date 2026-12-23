"""Compare networks on the current data without changing the current run."""

from dataclasses import replace
from functools import partial

import streamlit as st

from neuroscope.core import ACTIVATIONS
from neuroscope.studio import limits, state
from neuroscope.studio.charts.designs import validation
from neuroscope.studio.components import export_buttons, number, show
from neuroscope.studio.config import LayerConfig
from neuroscope.studio.designs import (
    Comparison,
    Design,
    Spread,
    conclusion,
    export,
    label,
    spread,
)


def _suggest(hidden: Design) -> list[str]:
    widths = [h.units for h in hidden]
    candidates = [
        widths,
        [max(1, w // 2) for w in widths],
        [min(limits.UNITS.high, w * 2) for w in widths],
        widths[:1],
        [8],
        [16, 8],
        [16],
        [32, 16],
        [32],
        [8, 8],
    ]
    return list(dict.fromkeys(", ".join(map(str, row)) for row in candidates))


def _layers(text: str, activation: str, hidden: Design) -> Design:
    if not text.strip():
        return ()
    parts = text.split(",")
    limits.HIDDEN_LAYERS.check(len(parts))
    layers = []
    for i, part in enumerate(parts):
        old = hidden[i] if i < len(hidden) else LayerConfig()
        layers.append(
            replace(
                old,
                units=int(part),
                activation=old.activation
                if activation == "Keep current"
                else activation,
            )
        )
    return tuple(layers)


def _setup() -> None:
    run = state.session()
    config = run.config
    left, right, start = st.columns(3)
    count = left.number_input("Designs", *limits.DESIGNS.range, 2)
    n = right.number_input("Starting seeds", *limits.DESIGN_SEEDS.range, 3)
    first = start.number_input("First seed", *limits.SEED.range, config.seed)
    seeds = tuple((first + i) % (limits.SEED.high + 1) for i in range(n))
    st.caption(
        f"Same data split for every design. Seeds: {', '.join(map(str, seeds))}."
    )
    st.caption("Enter one width per hidden layer, like 16, 8. Leave blank for none.")
    suggestions = _suggest(config.hidden)
    settings = []
    for i in range(count):
        a, b = st.columns(2)
        widths = a.text_input(f"Design {i + 1} widths", suggestions[i], max_chars=40)
        activation = b.selectbox(
            f"Design {i + 1} activation", ["Keep current", *ACTIVATIONS]
        )
        settings.append((widths, activation))
    st.write(
        f"{count} designs × {n} seeds × {config.epochs} epochs "
        f"= {count * n * config.epochs:,} total epochs"
    )
    try:
        designs = tuple(_layers(w, a, config.hidden) for w, a in settings)
    except ValueError:
        st.warning("Use up to six widths from 1 to 256, separated by commas.")
        return
    try:
        plan = Comparison(config, run.monitoring, designs, seeds)
    except ValueError as error:
        st.warning(str(error))
        return
    if st.button("Compare designs", type="primary"):
        state.compare(plan)
        st.rerun()


def render() -> None:
    """Refresh only the progress controls while trials are running."""
    plan = state.comparison()
    if plan and plan.running:
        st.fragment(_live, run_every=0.5)(plan)
        return
    _setup()
    if plan:
        if plan.cancelled:
            st.info("Comparison cancelled. Finished runs are kept.")
        if plan.results:
            _results(plan)


def _live(plan: Comparison) -> None:
    if st.button("Cancel comparison"):
        plan.cancel()
        st.rerun()
    plan.advance()
    if not plan.running:
        st.rerun()
    done = len(plan.results)
    epoch = plan.active.trainer.epoch if plan.active else 0
    i, j = divmod(done, len(plan.seeds))
    st.progress(
        (done * plan.config.epochs + epoch) / plan.total,
        text=f"Design {i + 1} of {len(plan.designs)} · seed {plan.seeds[j]} · "
        f"epoch {epoch} of {plan.config.epochs}",
    )
    _failures(plan)


def _failures(plan: Comparison) -> None:
    for t in plan.results:
        if t.failure:
            st.text(f"Failed: {t.design}, seed {t.seed} — {t.failure}")


def _display(value: Spread, percent: bool = False) -> str:
    return (
        f"{number(value.middle, percent)} "
        f"({number(value.low, percent)} to {number(value.high, percent)})"
    )


def _results(plan: Comparison) -> None:
    st.subheader("Last comparison")
    st.caption(
        f"{plan.config.epochs} epochs per run. Seeds: "
        f"{', '.join(map(str, plan.seeds))}. "
        "Successful runs show the median (lowest to highest)."
    )
    rows = []
    losses = {}
    available = []
    for design in plan.designs:
        name = label(design)
        trials = [t for t in plan.results if t.design == name]
        if not trials:
            continue
        good = [t for t in trials if not t.failure]
        row: dict[str, object] = {
            "Hidden layers": name,
            "Parameters": trials[0].parameters,
            "Finished": f"{len(good)}/{len(plan.seeds)}",
            "Failed": len(trials) - len(good),
        }
        if good:
            available.append(design)
            losses[name] = spread([t.val_loss for t in good if t.val_loss is not None])
            row["Validation loss"] = _display(losses[name])
            scores = [t.val_accuracy for t in good if t.val_accuracy is not None]
            if scores:
                row["Validation accuracy"] = _display(spread(scores), True)
            row["Flagged neurons"] = _display(
                spread([float(t.flagged) for t in good if t.flagged is not None])
            )
            row["Training seconds"] = _display(spread([t.seconds for t in good]))
        rows.append(row)
    st.dataframe(rows, hide_index=True)
    _failures(plan)
    if losses:
        show(validation(losses), "design_losses")
        if not plan.cancelled and all(not t.failure for t in plan.results):
            if len(plan.seeds) > 1:
                st.write(conclusion(losses))
            else:
                st.write(
                    "One starting seed cannot show whether a difference is more than "
                    "chance. Use several to compare designs."
                )
        st.caption(
            "Choosing by validation loss makes that estimate slightly optimistic."
        )
    export_buttons("designs", partial(export, plan.results))
    if available:
        chosen = st.selectbox("Design for a fresh run", available, format_func=label)
        if st.button("Use this design"):
            state.new_session(replace(plan.config, hidden=chosen))
            st.rerun()
