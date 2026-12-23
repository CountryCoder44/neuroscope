"""Train on the user's own CSV file."""

import streamlit as st

from neuroscope.core.tables import MAX_BYTES, MAX_FEATURES, MAX_ROWS, Table, read_csv
from neuroscope.studio import limits, state
from neuroscope.studio.config import TableConfig
from neuroscope.studio.session import TrainingSession
from neuroscope.studio.views.data_preview import preview

CLASS, NUMBER = "A class", "A number"


def render(run: TrainingSession) -> None:
    """Draw the controls and a preview."""
    left, right = st.columns([1, 2], gap="large")
    with left:
        table = _choose_table()
        config = _choose_columns(run, table) if table else None
    if config:
        with right:
            preview(config.load())


def _choose_table() -> Table | None:
    file = st.file_uploader(
        "CSV file",
        type=["csv", "tsv", "txt"],
        max_upload_size=MAX_BYTES // 1_000_000,
    )
    if not file:
        current = state.table()
        if current:
            st.caption(f"Using {current.name}, {current.rows:,} rows.")
            return current
        st.info(
            "The first row must name the columns. Each row after it is one sample. "
            f"Up to {MAX_ROWS:,} rows. Your file stays on this computer."
        )
        return None
    try:
        table = read_csv(file.getvalue(), file.name)
    except ValueError as error:
        st.error(str(error))
        return None
    st.caption(f"{table.rows:,} rows and {len(table.columns)} columns.")
    return table


def _choose_columns(run: TrainingSession, table: Table) -> TableConfig | None:
    """Show controls for the table. Keys include it, so a new file starts afresh."""
    used = run.config.data
    old = used if isinstance(used, TableConfig) and used.table == table else None
    key = f"own_{table.digest[:12]}"
    target = st.selectbox(
        "What to predict",
        table.columns,
        table.columns.index(old.target) if old else len(table.columns) - 1,
        key=f"{key}_target",
    )
    old = old if old and old.target == target else None
    key = f"{key}_{table.columns.index(target)}"
    number = table.suggest_task(target) == "regression"
    kind = st.radio(
        "It is",
        (CLASS, NUMBER),
        int(old.predict_number if old else number),
        horizontal=True,
        key=f"{key}_kind",
    )
    others = [c for c in table.columns if c != target]
    numeric = [c for c in table.numeric_columns() if c != target]
    features = st.multiselect(
        "Features to learn from",
        others,
        list(old.features) if old else numeric[:MAX_FEATURES],
        max_selections=MAX_FEATURES,
        key=f"{key}_features",
    )
    skipped = [c for c in others if c not in numeric]
    if skipped:
        st.text(f"Left out, because they contain text or gaps: {', '.join(skipped)}")
    split = st.slider(
        "Validation share",
        *limits.VALIDATION_SPLIT.range,
        float(old.validation_split) if old else 0.25,
        0.05,
        key=f"{key}_split",
    )
    seed = st.number_input(
        "Seed", *limits.SEED.range, old.seed if old else 42, key=f"{key}_seed"
    )
    normalize = st.toggle(
        "Normalize features",
        old.normalize if old else True,
        key=f"{key}_normalize",
        help="The scaling is calculated from training data only.",
    )
    try:
        config = TableConfig(
            table, tuple(features), target, kind == NUMBER, seed, split, normalize
        )
    except ValueError as error:
        st.error(str(error))
        return None
    if st.button("Use this data", type="primary", disabled=config == used):
        state.new_session(run.config.with_data(config))
        st.rerun()
    st.caption("Changing the data starts a new, untrained network.")
    return config
