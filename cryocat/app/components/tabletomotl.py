"""Shared "table → motl" sidebar component.

``get_table_to_motl(prefix)`` builds the layout.
``register_table_to_motl_callbacks(app, prefix, *, source_table_id, id_column)``
wires the callbacks.

The component writes table columns into a target motl from the pool, matching
by a chosen key column or by row position.  It can also create a filtered copy
of the target motl containing only the matched particles.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from dash import html, ctx, Input, Output, State, ALL, Patch, no_update
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc

from cryocat.core.cryomotl import Motl
from cryocat.app import ids as _ids
from cryocat.app import styles
from cryocat.app import formgen
from cryocat.app.formgen import make_dropdown
from cryocat.app.pool import (
    PoolState, insert_motl as _insert_motl, get_motl as _get_motl, get_rows as _get_rows, PoolPayloadMissing, get_id_column,
)


_NU3 = (no_update, no_update, no_update)

# Placeholder value for the "row position" option in the match-source dropdown.
_ROW_POSITION = "__row_position__"

# Status note of a write that ran without a session record.
_NOT_RECORDED = " (not in the session record)"

# The identity column of a pool motl, where matching against the motl starts.
_MOTL_ID_COLUMN = get_id_column({"motl_id": ""})


def _parse_fill_value(raw: str | None) -> tuple[float | None, str | None]:
    """Parse and validate the user-supplied fill value.

    Returns ``(value, None)`` on success or ``(None, error_message)`` on failure.
    Accepts any floating-point number or the string ``'NaN'`` (case-insensitive);
    an empty or missing value is NaN.
    """
    s = "" if raw is None else str(raw).strip()
    if s == "" or s.lower() == "nan":
        return float("nan"), None
    try:
        return float(s), None
    except ValueError:
        return None, f"'{s}' is not a valid fill value — enter a number or NaN."


def _check_match(motl_df, src_df, pairs, match_src_col, match_motl_col) -> str | None:
    """Why the source cannot be written into the motl as chosen, or ``None`` when it can."""
    errors = [f"Source has no column '{s}'." for s, _ in pairs if s not in src_df.columns]
    errors += [f"'{d}' is not a motl column." for _, d in pairs if d not in Motl.motl_columns]
    if match_src_col == _ROW_POSITION:
        if len(src_df) != len(motl_df):
            errors.append(f"Row count mismatch: table has {len(src_df)}, motl has {len(motl_df)}.")
    elif match_src_col not in src_df.columns:
        errors.append(f"Source has no column '{match_src_col}'.")
    elif match_motl_col not in motl_df.columns:
        errors.append(f"The motl has no column '{match_motl_col}'.")
    return " ".join(errors) or None


def _match_status(motl_df, src_df, match_src_col, match_motl_col, fill_value, keep_only_matched) -> str:
    """How the rows of the source and the particles of the motl matched."""
    if match_src_col == _ROW_POSITION:
        return f"{len(motl_df)} rows written by position"
    src_keys = src_df[match_src_col].dropna()
    motl_keys = motl_df[match_motl_col]
    n_with_row = int(motl_keys.isin(src_keys).sum())
    n_rows_no_particle = int((~src_keys.isin(motl_keys)).sum())
    if keep_only_matched:
        parts = [f"{n_with_row} particles kept"]
    else:
        fv_display = "NaN" if pd.isna(fill_value) else str(fill_value)
        parts = [f"{n_with_row} matched"]
        if len(motl_df) > n_with_row:
            parts.append(f"{len(motl_df) - n_with_row} particle(s) without a row (filled {fv_display})")
    if n_rows_no_particle > 0:
        parts.append(f"{n_rows_no_particle} row(s) without a particle dropped")
    return ", ".join(parts)


def _bound_table(ref, src_df: pd.DataFrame) -> pd.DataFrame | None:
    """The table the session record names, that the page table *src_df* is an unchanged copy of.

    A page table is a copy of a data-pool entry, which the record names
    (``nn_1.df``); ``None`` when there is no such entry or the copy has changed.
    """
    from cryocat.app import datapool as _datapool
    from cryocat.app import provenance as _prov

    if _prov.var_for_obj(src_df):
        return src_df
    owner = _datapool.copy_owner(ref)
    payload = _datapool._payloads.get(owner) if owner else None
    bound = _datapool.as_table(payload) if payload is not None else None
    if bound is None or not _prov.var_for_obj(bound) or not bound.equals(src_df):
        return None
    return bound


def _source_rows(ref, src_df: pd.DataFrame, selected_rows: list | None):
    """``(rows, recorded)``: the source rows to write, and whether they come from a named table.

    All rows of a named table are the table itself; selected rows of it are
    recorded as a query on its identity column.  Rows of an unnamed table, or
    selected rows without an identity column, are not in the record.
    """
    from cryocat.app.apputils import run_operation
    from cryocat.app.pool import get_id_column

    bound = _bound_table(ref, src_df)
    if selected_rows is None:
        return (src_df, False) if bound is None else (bound, True)
    id_col = get_id_column(ref)
    if bound is None or id_col not in bound.columns:
        return pd.DataFrame(selected_rows), False
    ids = [row[id_col] for row in selected_rows]
    return run_operation(bound.query, {"expr": f"`{id_col}` in {ids!r}"}), True


def _do_write_cols(
    target_id, pairs, match_src_col, match_motl_col, fill_raw,
    src, selected_rows, registry, pool_meta, next_id,
):
    """Write multiple source→destination column pairs into the target motl atomically.

    *src* is ``(ref, table)`` of the page table; *selected_rows* the rows to
    write, or ``None`` for all.
    """
    from cryocat.app.pool import replace_motl_rows
    from cryocat.app.components.tableeditor import _motl_rows_target

    # Matching by row position leaves no particle unmatched, so the (hidden) fill field is not read.
    fill_value, fill_err = (float("nan"), None) if match_src_col == _ROW_POSITION else _parse_fill_value(fill_raw)
    if fill_err:
        return fill_err, *_NU3
    if not pairs:
        return "No column pairs specified.", *_NU3
    try:
        motl_df = _get_rows(target_id)
    except PoolPayloadMissing:
        return "Target motl not found in pool.", *_NU3
    ref, table = src
    preview = table if selected_rows is None else pd.DataFrame(selected_rows)
    err = _check_match(motl_df, preview, pairs, match_src_col, match_motl_col)
    if err:
        return "Validation failed — no changes written. " + err, *_NU3

    src_df, named = _source_rows(ref, table, selected_rows)
    motl = _get_motl(target_id)
    recorded = named and _motl_rows_target(target_id) is not None
    # Recorded as the one call on the motl; not in the session record when the table (or the motl) has no script name.
    _assign(motl, src_df, pairs, match_src_col, match_motl_col, fill_value, recorded)
    pool_state = replace_motl_rows(PoolState.from_stores(registry, pool_meta, next_id), target_id, motl.df)

    status_extra = _match_status(motl_df, src_df, match_src_col, match_motl_col, fill_value, False)
    pair_desc = ", ".join(f"'{s}'→'{d}'" for s, d in pairs)
    return (f"Wrote {len(pairs)} pair(s) ({pair_desc}) — {status_extra}."
            f"{'' if recorded else _NOT_RECORDED}", *pool_state.to_stores())


def _do_create_motl(
    target_id, pairs, match_src_col, match_motl_col, label,
    src, selected_rows, registry, pool_meta, next_id,
):
    """Copy the target motl keeping only matched particles; optionally write table columns.

    *src* and *selected_rows* as for :func:`_do_write_cols`.
    """
    from cryocat.app.apputils import run_direct, run_operation_to_pool, run_recorded
    from cryocat.app.pool import replace_motl_rows
    from cryocat.app.components.tableeditor import _motl_rows_target

    try:
        target = _get_rows(target_id)
    except PoolPayloadMissing:
        return "Target motl not found in pool.", *_NU3
    ref, table = src
    preview = table if selected_rows is None else pd.DataFrame(selected_rows)
    err = _check_match(target, preview, pairs, match_src_col, match_motl_col)
    if err:
        return "Validation failed — motl not created. " + err, *_NU3

    src_df, named = _source_rows(ref, table, selected_rows) if pairs else (preview, False)
    recorded = (named or not pairs) and _motl_rows_target(target_id) is not None
    run = run_recorded if recorded else run_direct
    # The matched particles of the target motl, as a query on its match column.
    if match_src_col == _ROW_POSITION:
        kept_keys = target[_MOTL_ID_COLUMN].tolist()
        key_col = _MOTL_ID_COLUMN
    else:
        key_col = match_motl_col
        kept_keys = target[key_col][target[key_col].isin(src_df[match_src_col].dropna())].unique().tolist()
    try:
        kept = run(target.query, {"expr": f"`{key_col}` in {kept_keys!r}"}, check=_require_particles)
    except ValueError as exc:
        return str(exc), *_NU3

    pool_state = PoolState.from_stores(registry, pool_meta, next_id)
    if recorded:
        pool_state, new_id, _ = run_operation_to_pool(Motl, {"motl_df": kept}, pool_state, label=label)
    else:
        # Not in the session record: the table (or the motl) has no script name.
        pool_state, new_id = _insert_motl(pool_state, kept, label=label)
    motl_df = kept
    if pairs:
        motl = _get_motl(new_id)
        _assign(motl, src_df, pairs, match_src_col, match_motl_col, float("nan"), recorded)
        pool_state = replace_motl_rows(pool_state, new_id, motl.df)
        motl_df = motl.df
    status_extra = _match_status(target, src_df, match_src_col, match_motl_col, None, True)
    display_label = pool_state.registry[new_id]["label"]
    col_note = f", {len(pairs)} column(s) written" if pairs else ""
    unrecorded = _NOT_RECORDED if pairs and not recorded else ""
    return (
        f"Created '{display_label}' with {len(motl_df)} particles ({status_extra}{col_note}).{unrecorded}",
        *pool_state.to_stores(),
    )


def _assign(motl: Motl, src_df: pd.DataFrame, pairs, match_src_col, match_motl_col, fill_value, recorded) -> None:
    """Write the *pairs* of columns of *src_df* into *motl* with :meth:`Motl.assign_column`, recorded when *recorded*."""
    from cryocat.app.logger import invoke_operation

    by_row = match_src_col == _ROW_POSITION
    kwargs = {
        "input_df": src_df,
        "column_pairs": {dst: src for src, dst in pairs},
        "input_match_column": None if by_row else match_src_col,
        "motl_match_column": None if by_row else match_motl_col,
        "fill_value": fill_value,
    }
    if recorded:
        invoke_operation(motl.assign_column, kwargs)
    else:
        motl.assign_column(**kwargs)


def _require_particles(motl_df: pd.DataFrame) -> None:
    """Raise when no particle matched, so no motl is created."""
    if motl_df.empty:
        raise ValueError("No particles matched the source table.")


def column_pair_row(id_prefix: str, index: int, source_opts: list, dest_opts: list) -> html.Div:
    """One "source column → destination column" pair of a form; pairs are added with an Add pair button.

    The dropdown ids are ``{"type": f"{id_prefix}-val-col", "index": index}`` and
    ``{"type": f"{id_prefix}-dst-col", "index": index}``.
    """
    return html.Div(
        [
            make_dropdown(
                {"type": f"{id_prefix}-val-col", "index": index},
                source_opts,
                None,
                clearable=True,
                placeholder=f"Source {index + 1}…",
                style={"flex": "1"},
            ),
            html.Span("→", style={"padding": "0 0.4rem", "lineHeight": "2"}),
            make_dropdown(
                {"type": f"{id_prefix}-dst-col", "index": index},
                dest_opts,
                None,
                clearable=True,
                placeholder=f"Dest {index + 1}…",
                style={"flex": "1"},
            ),
        ],
        style={"display": "flex", "gap": "0.25rem", "marginBottom": "0.25rem"},
    )


def get_table_to_motl(prefix: str, *, show_rows_mode: bool = True) -> html.Div:
    """Return sidebar content for table→motl operations."""
    _motl_opts = [{"label": c, "value": c} for c in Motl.motl_columns]
    _match_src_opts = [{"label": "row position", "value": _ROW_POSITION}]
    return html.Div(
        [
            formgen.form_row(
                f"{prefix}_target_motl",
                make_dropdown(
                    f"{prefix}-ttm-target-motl",
                    [],
                    None,
                    clearable=True,
                    placeholder="Choose motl from pool…",
                ),
                "Target motl from the editor pool",
                label_id=f"{prefix}-ttm-target-motl-lbl",
                label_text="Target motl",
            ),
            html.Div(
                [
                    html.Hr(style={"margin": "0.4rem 0"}),
                    formgen.form_row(
                        f"{prefix}_match_src_col",
                        make_dropdown(
                            f"{prefix}-ttm-match-src-col",
                            _match_src_opts,
                            _ROW_POSITION,
                            clearable=False,
                        ),
                        "Source column whose values are looked up in the motl column below, "
                        "or 'row position' to match row by row (both need the same number of rows)",
                        label_id=f"{prefix}-ttm-match-src-col-lbl",
                        label_text="Match source on",
                    ),
                    html.Div(
                        formgen.form_row(
                            f"{prefix}_match_motl_col",
                            make_dropdown(
                                f"{prefix}-ttm-match-motl-col",
                                _motl_opts,
                                _MOTL_ID_COLUMN,
                                clearable=False,
                            ),
                            "Motl column to match source key values against",
                            label_id=f"{prefix}-ttm-match-motl-col-lbl",
                            label_text="Match motl on",
                        ),
                        id=f"{prefix}-ttm-match-motl-row",
                        style={"display": "none"},
                    ),
                ],
                style={"marginBottom": styles.SECTION_GAP},
            ),
            html.Div(
                [
                    html.Label(
                        "Column pairs (source → dest):",
                        style={"fontSize": styles.FONT_SM, "fontWeight": 600, "marginBottom": "0.2rem"},
                    ),
                    html.P(
                        "Select source and destination for each pair. Empty rows are skipped. "
                        "All or none are written.",
                        style={"fontSize": styles.FONT_SM, "color": styles.COLOR_MUTED, "marginBottom": "0.4rem"},
                    ),
                    html.Div([column_pair_row(f"{prefix}-ttm", 0, [], _motl_opts)], id=f"{prefix}-ttm-pairs"),
                    dbc.Button("Add pair", id=f"{prefix}-ttm-add-pair-btn", color=styles.BTN_NEUTRAL,
                               size="sm", n_clicks=0),
                ],
                style={"marginBottom": styles.SECTION_GAP},
            ),
            html.Div(
                formgen.form_row(
                    f"{prefix}_fill_value",
                    html.Div(
                        [
                            dbc.Input(
                                id=f"{prefix}-ttm-fill-value",
                                placeholder="NaN",
                                size="sm",
                                type="text",
                                style={"marginBottom": "0.15rem"},
                            ),
                            html.Small(
                                "⚠ NaN will be saved as 0 by the EM writer.",
                                id=f"{prefix}-ttm-fill-nan-warn",
                                style={"color": styles.COLOR_POSITIVE},
                            ),
                        ]
                    ),
                    "Value written to motl particles with no matching source row: a number, "
                    "or empty for NaN (key matching, Write to motl only). Not used by Create motl.",
                    label_id=f"{prefix}-ttm-fill-value-lbl",
                    label_text="Fill unmatched",
                ),
                id=f"{prefix}-ttm-fill-section",
                style={"display": "none"},
            ),
            html.Div(
                [
                    html.Hr(style={"margin": "0.4rem 0"}),
                    formgen.form_row(
                        f"{prefix}_rows_mode",
                        dbc.RadioItems(
                            id=f"{prefix}-ttm-rows-mode",
                            options=[
                                {"label": "All rows", "value": "all"},
                                {"label": "Selected rows only", "value": "selected"},
                            ],
                            value="all",
                            inline=True,
                            className="sidebar-checklist",
                            labelStyle={"marginRight": "0.7rem"},
                        ),
                        "Which rows to include when writing or creating a new motl",
                        label_id=f"{prefix}-ttm-rows-mode-lbl",
                        label_text="Rows to include",
                    ),
                ],
                style={} if show_rows_mode else {"display": "none"},
            ),
            formgen.form_row(
                f"{prefix}_motl_label",
                dbc.Input(id=f"{prefix}-ttm-label", placeholder="Optional label", size="sm"),
                "Label for the new motl entry in the editor",
                label_id=f"{prefix}-ttm-label-lbl",
                label_text="New motl label",
                truly_optional=True,
            ),
            html.Div(
                [
                    dbc.Button(
                        "Write columns to motl",
                        id=f"{prefix}-ttm-write-btn",
                        color=styles.BTN_PRIMARY,
                        size="sm",
                        disabled=True,
                        style={"width": "100%", "marginBottom": "0.3rem"},
                    ),
                    dbc.Button(
                        "Create new motl",
                        id=f"{prefix}-ttm-create-btn",
                        color=styles.BTN_SECONDARY,
                        size="sm",
                        disabled=True,
                        style={"width": "100%"},
                    ),
                ]
            ),
            html.Div(
                id=f"{prefix}-ttm-status",
                style={"fontSize": styles.FONT_SM, "color": styles.COLOR_MUTED, "marginTop": "0.4rem"},
            ),
        ],
        style={"padding": "0.5rem 0"},
    )


def register_table_to_motl_callbacks(
    app,
    prefix: str,
    *,
    source_table_id: str = "",
    id_column: str = "qp_id",
    source_store_id: str | None = None,
    source_sel_store_id: str | None = None,
    resolve_df: Callable | None = None,
    ready_store_id: str | None = None,
) -> None:
    """Register all callbacks for a table→motl component instance.

    Parameters
    ----------
    app:
        The Dash application.
    prefix:
        Must match the prefix passed to :func:`get_table_to_motl`.
    source_table_id:
        Id of the ``AgGrid`` whose ``selectedRows`` supply selected rows.
        ``rowData`` is watched for columns only when *source_store_id* is not
        provided.  Unused when both *source_store_id* and
        *source_sel_store_id* are set.
    id_column:
        Retained for backward compatibility with call sites; no longer used
        for matching (the user selects match columns at runtime).
    source_store_id:
        Optional ``dcc.Store`` holding the table's data reference (used with
        infinite/server-side row models where ``rowData`` is never populated).
    source_sel_store_id:
        Optional ``dcc.Store`` whose ``data`` holds the selected rows list.
        When provided, replaces ``State(source_table_id, "selectedRows")``.
    resolve_df:
        Callable ``(store_data) -> pd.DataFrame | None`` required when
        *source_store_id* is provided.
    ready_store_id:
        Optional page ``dcc.Store`` holding ``{"ready": bool, "reason": str}``:
        whether the page has the source the action buttons need, and the
        buttons' title (why not, or what they act on).  The buttons are
        enabled only when it is ready and a target motl is picked.  Without
        it only the target counts.
    """
    _has_store = source_store_id is not None and resolve_df is not None
    _has_sel_store = source_sel_store_id is not None

    # Pool registry → target-motl options.
    app.clientside_callback(
        """function(registry) {
            var reg = registry || {};
            return Object.keys(reg).map(function(k) {
                return {label: (reg[k].label || k), value: k};
            });
        }""",
        Output(f"{prefix}-ttm-target-motl", "options"),
        Input(_ids.POOL_REGISTRY, "data"),
    )

    # Action buttons: enabled only when a target motl is picked and, when the
    # page gives its readiness (ready_store_id), the page has its source.
    _gate_inputs = [Input(f"{prefix}-ttm-target-motl", "value")]
    if ready_store_id is not None:
        _gate_inputs.append(Input(ready_store_id, "data"))
    app.clientside_callback(
        """function(target, ready) {
            var paged = arguments.length > 1;
            var r = ready || {};
            var reason = "";
            if (paged && !r.ready) {
                reason = r.reason || "The page has no source for motl operations yet.";
            } else if (!target) {
                reason = "Pick a target motl.";
            }
            var off = reason !== "";
            var title = off ? reason : (r.reason || "");
            return [off, title, off, title];
        }""",
        Output(f"{prefix}-ttm-write-btn", "disabled"),
        Output(f"{prefix}-ttm-write-btn", "title"),
        Output(f"{prefix}-ttm-create-btn", "disabled"),
        Output(f"{prefix}-ttm-create-btn", "title"),
        *_gate_inputs,
    )

    # Show/hide motl key row and fill section when match-source switches between
    # row-position and key-column mode.
    app.clientside_callback(
        """function(val) {
            var isKey = val && val !== '__row_position__';
            var show = isKey ? {} : {"display": "none"};
            return [show, show];
        }""",
        Output(f"{prefix}-ttm-match-motl-row", "style"),
        Output(f"{prefix}-ttm-fill-section", "style"),
        Input(f"{prefix}-ttm-match-src-col", "value"),
        prevent_initial_call=True,
    )

    # Show/hide the NaN warning inside the fill section; an empty value is NaN.
    app.clientside_callback(
        """function(val) {
            var s = (val || '').trim().toLowerCase();
            return (s === 'nan' || s === '') ? {} : {"display": "none"};
        }""",
        Output(f"{prefix}-ttm-fill-nan-warn", "style"),
        Input(f"{prefix}-ttm-fill-value", "value"),
        prevent_initial_call=True,
    )

    # Auto-select default for match-src-col when source options update:
    # pick the current motl key column name if it appears in source, else row position.
    app.clientside_callback(
        """function(options, motlCol) {
            var vals = (options || []).map(function(o) { return o.value; });
            if (motlCol && vals.indexOf(motlCol) >= 0) return motlCol;
            return '__row_position__';
        }""",
        Output(f"{prefix}-ttm-match-src-col", "value"),
        Input(f"{prefix}-ttm-match-src-col", "options"),
        State(f"{prefix}-ttm-match-motl-col", "value"),
        prevent_initial_call=True,
    )

    # Populate source column dropdowns (val-col-* and match-src-col) when source data changes.
    _val_col_all = {"type": f"{prefix}-ttm-val-col", "index": ALL}
    _dst_col_all = {"type": f"{prefix}-ttm-dst-col", "index": ALL}
    if _has_store:
        @app.callback(
            Output(f"{prefix}-ttm-match-src-col", "options"),
            Output(_val_col_all, "options"),
            Input(source_store_id, "data"),
            State(_val_col_all, "id"),
            prevent_initial_call=True,
        )
        def _populate_val_cols(ref, pair_ids):
            df = resolve_df(ref)
            cols = [{"label": c, "value": c} for c in df.columns] if df is not None and not df.empty else []
            match_opts = [{"label": "row position", "value": _ROW_POSITION}] + cols
            return match_opts, [cols] * len(pair_ids)
    elif source_table_id:
        @app.callback(
            Output(f"{prefix}-ttm-match-src-col", "options"),
            Output(_val_col_all, "options"),
            Input(source_table_id, "rowData"),
            State(_val_col_all, "id"),
            prevent_initial_call=True,
        )
        def _populate_val_cols(row_data, pair_ids):
            cols = (
                [{"label": c, "value": c} for c in pd.DataFrame(row_data or []).columns]
                if row_data else []
            )
            match_opts = [{"label": "row position", "value": _ROW_POSITION}] + cols
            return match_opts, [cols] * len(pair_ids)

    # A new pair row offers the source columns the others already offer.
    @app.callback(
        Output(f"{prefix}-ttm-pairs", "children"),
        Input(f"{prefix}-ttm-add-pair-btn", "n_clicks"),
        State(f"{prefix}-ttm-match-src-col", "options"),
        State(_val_col_all, "id"),
        prevent_initial_call=True,
    )
    def _add_pair(_n, match_opts, pair_ids):
        source_opts = [o for o in (match_opts or []) if o.get("value") != _ROW_POSITION]
        index = max((i["index"] for i in pair_ids), default=-1) + 1
        rows = Patch()
        rows.append(column_pair_row(f"{prefix}-ttm", index, source_opts, [{"label": c, "value": c} for c in Motl.motl_columns]))
        return rows

    # Build conditional State lists — no empty-string IDs are ever added.
    _act_extra = (
        [State(source_store_id, "data")] if _has_store
        else ([State(source_table_id, "rowData")] if source_table_id else [])
    )
    _sel_states = (
        [State(source_sel_store_id, "data")] if _has_sel_store
        else ([State(source_table_id, "selectedRows")] if source_table_id else [])
    )
    _has_raw = bool(_act_extra)
    _has_sel = bool(_sel_states)

    @app.callback(
        Output(f"{prefix}-ttm-status", "children"),
        Output(_ids.POOL_REGISTRY, "data", allow_duplicate=True),
        Output(_ids.POOL_META, "data", allow_duplicate=True),
        Output(_ids.POOL_NEXT_ID, "data", allow_duplicate=True),
        Input(f"{prefix}-ttm-write-btn", "n_clicks"),
        Input(f"{prefix}-ttm-create-btn", "n_clicks"),
        State(f"{prefix}-ttm-target-motl", "value"),
        State(_val_col_all, "value"),
        State(_dst_col_all, "value"),
        State(f"{prefix}-ttm-rows-mode", "value"),
        State(f"{prefix}-ttm-label", "value"),
        State(f"{prefix}-ttm-match-src-col", "value"),
        State(f"{prefix}-ttm-match-motl-col", "value"),
        State(f"{prefix}-ttm-fill-value", "value"),
        *_act_extra,
        *_sel_states,
        State(_ids.POOL_REGISTRY, "data"),
        State(_ids.POOL_META, "data"),
        State(_ids.POOL_NEXT_ID, "data"),
        prevent_initial_call=True,
    )
    def _act(_write_click, _create_click, target_id, val_cols, dst_cols, *rest):
        _i = 0
        rows_mode = rest[_i]; _i += 1
        label = rest[_i]; _i += 1
        match_src_col = rest[_i] or _ROW_POSITION; _i += 1
        match_motl_col = rest[_i] or _MOTL_ID_COLUMN; _i += 1
        fill_raw = rest[_i]; _i += 1
        if _has_raw:
            raw_data = rest[_i]; _i += 1
        else:
            raw_data = []
        if _has_sel:
            selected_rows = rest[_i]; _i += 1
        else:
            selected_rows = []
        registry = rest[_i]; _i += 1
        pool_meta = rest[_i]; _i += 1
        next_id = rest[_i]

        if _has_store:
            src = (raw_data, resolve_df(raw_data))
        else:
            src = (None, pd.DataFrame(raw_data or []))
        selected = (rows_mode or "all") == "selected"
        if selected and not selected_rows:
            return "No rows selected.", *_NU3
        if not selected and (src[1] is None or src[1].empty):
            return "No rows in table.", *_NU3
        selected_rows = list(selected_rows) if selected else None

        if ctx.triggered_id == f"{prefix}-ttm-write-btn":
            pairs = [(vc, dc) for vc, dc in zip(val_cols, dst_cols) if vc and dc]
            if not pairs:
                return "Choose at least one source and destination column pair.", *_NU3
            return _do_write_cols(
                target_id, pairs, match_src_col, match_motl_col, fill_raw,
                src, selected_rows, registry, pool_meta, next_id,
            )
        if ctx.triggered_id == f"{prefix}-ttm-create-btn":
            pairs = [(vc, dc) for vc, dc in zip(val_cols, dst_cols) if vc and dc]
            return _do_create_motl(
                target_id, pairs, match_src_col, match_motl_col,
                label, src, selected_rows, registry, pool_meta, next_id,
            )
        raise PreventUpdate
