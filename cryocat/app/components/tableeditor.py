"""Table editor component — transformation panel for motl and data-pool entries (W1–W7).

Layout
------
``get_table_editor(prefix, *, multi_source)`` returns the form Div that goes
inside an Offcanvas or modal.  It includes a source entry picker
(:mod:`entrypicker`) so the user can select any motl or DataFrame-kind data
pool entry as the operation's input.

``register_table_editor_callbacks(app, prefix, *, multi_source)`` wires all
callbacks.

Source types and result routing (W4)
-------------------------------------
Source = motl pool entry (``{"motl_id": …}``):
  • result satisfies motl schema  → inserted into motl pool; motl editor updates
  • result drops required column  → inserted into data pool; status states why

Source = data pool DataFrame entry (``{"data_id": …}``):
  • result satisfies motl schema AND "Add to motl pool" checked → both pools
  • otherwise                                                   → data pool only

Commit path (W6)
----------------
Every Apply click routes through :func:`~apputils.run_operation`.  DataFrame
arguments render as a placeholder in the logged script line — a known
limitation of ``_render_value`` in logger.py for server-side payloads.
"""
from __future__ import annotations

from dash import html, dcc, Input, Output, State, ALL, Patch, no_update
import dash_bootstrap_components as dbc
from dash.exceptions import PreventUpdate

from cryocat.app import ids, styles, formgen
from cryocat.app import datapool as dp_module
from cryocat.app.apputils import run_recorded
from cryocat.app.components import _tableops as ops
from cryocat.app.components import entrypicker
from cryocat.app import pool as _pool
from cryocat.app.pool import replace_motl_rows
from cryocat.app.components.tabletomotl import _ROW_POSITION, _parse_fill_value, column_pair_row

# "Copy from" value of the assign form for the selected entry itself.
_THIS_TABLE = "__this_table__"
_THIS_TABLE_OPT = {"label": "This table", "value": _THIS_TABLE}
_ROW_POSITION_OPT = {"label": "row position", "value": _ROW_POSITION}


# ── Operation lists ────────────────────────────────────────────────────────────

_OPS_SINGLE: list[dict] = [
    {"label": "Derive column",   "value": "derive"},
    {"label": "Rename columns",  "value": "rename"},
    {"label": "Drop columns",    "value": "drop"},
    {"label": "Reorder columns", "value": "reorder"},
    {"label": "Cast column",     "value": "cast"},
    {"label": "Assign column",   "value": "assign_column"},
    {"label": "Sort rows",       "value": "sort"},
]

_OPS_MULTI: list[dict] = _OPS_SINGLE + [
    {"label": "Merge tables",      "value": "merge"},
    {"label": "Concat tables",     "value": "concat"},
    {"label": "Positional merge",  "value": "positional_merge"},
]

_ALL_SECTIONS: list[str] = [
    "derive", "rename", "drop", "reorder", "cast", "sort",
    "merge", "concat", "positional_merge", "assign_column",
]


# ── Layout ─────────────────────────────────────────────────────────────────────

def get_table_editor(
    prefix: str,
    *,
    multi_source: bool = False,
    working_copy_mode: bool = False,
) -> html.Div:
    """Return the editor panel content div.

    All section divs (including merge / concat) are always present in the DOM
    so callbacks referencing their IDs remain valid regardless of *multi_source*.
    When ``multi_source=False`` merge/concat options are absent from the
    operation dropdown so those sections are never shown.

    When ``working_copy_mode=True`` the Apply button writes to a server-side
    working copy instead of the pools; a ``{prefix}-wc-changed`` store is added
    to the layout to signal downstream callbacks.
    """
    op_list = _OPS_MULTI if multi_source else _OPS_SINGLE
    col_opts: list[dict] = []   # placeholder; populated by _on_source_change

    # ── Source picker ────────────────────────────────────────────────────
    source_picker = entrypicker.get_entry_picker(f"{prefix}-src")

    # ── Op selector + result label ───────────────────────────────────────
    header = html.Div([
        formgen.form_row(
            "operation",
            formgen.make_dropdown(
                f"{prefix}-op-dd", op_list, None, clearable=True,
            ),
            "Select the transformation to apply to the selected entry.",
            label_id=f"{prefix}-op-lbl",
            label_text="Operation",
        ),
        formgen.form_row(
            "result_label",
            dbc.Input(id=f"{prefix}-label", type="text", placeholder="auto"),
            "Human-readable name for the result table (blank = auto-generated).",
            truly_optional=True,
            label_id=f"{prefix}-label-lbl",
            label_text="Result label",
        ),
    ])

    # ── Derive ───────────────────────────────────────────────────────────
    derive_section = html.Div(
        id=f"{prefix}-derive-section",
        style={"display": "none"},
        children=[
            formgen.form_row(
                "new_column_name",
                dbc.Input(id=f"{prefix}-derive-name", type="text", placeholder="new_col"),
                "Name for the new (or replaced) column.",
                label_id=f"{prefix}-derive-name-lbl",
                label_text="Column name",
            ),
            formgen.form_row(
                "expression",
                dbc.Textarea(
                    id=f"{prefix}-derive-expr",
                    placeholder="e.g.  geom2 * 2   or   score > 0.5",
                    style={"height": "64px", "resize": "none", "fontSize": styles.FONT_SM},
                ),
                "pandas.eval expression. Column names are available directly. "
                "Arithmetic, comparison, and boolean operators are supported (W7).",
                label_id=f"{prefix}-derive-expr-lbl",
                label_text="Expression",
            ),
        ],
    )

    # ── Rename ───────────────────────────────────────────────────────────
    rename_section = html.Div(
        id=f"{prefix}-rename-section",
        style={"display": "none"},
        children=[
            formgen.form_row(
                "rename_pairs",
                dbc.Textarea(
                    id=f"{prefix}-rename-map",
                    placeholder="old_col=new_col\nother_col=renamed",
                    style={"height": "100px", "resize": "none", "fontSize": styles.FONT_SM},
                ),
                "One old_name=new_name pair per line. Lines without '=' are ignored.",
                label_id=f"{prefix}-rename-map-lbl",
                label_text="Rename pairs",
            ),
        ],
    )

    # ── Drop ─────────────────────────────────────────────────────────────
    drop_section = html.Div(
        id=f"{prefix}-drop-section",
        style={"display": "none"},
        children=[
            formgen.form_row(
                "drop_columns",
                formgen.make_dropdown(
                    f"{prefix}-drop-dd", col_opts, None, clearable=True, multi=True,
                ),
                "Columns to remove from the result. Columns not present are silently ignored.",
                label_id=f"{prefix}-drop-lbl",
                label_text="Drop columns",
            ),
        ],
    )

    # ── Reorder ──────────────────────────────────────────────────────────
    reorder_section = html.Div(
        id=f"{prefix}-reorder-section",
        style={"display": "none"},
        children=[
            formgen.form_row(
                "column_order",
                formgen.make_dropdown(
                    f"{prefix}-reorder-dd", col_opts, None, clearable=True, multi=True,
                ),
                "Select columns in the desired leading order. Unselected columns are appended after.",
                label_id=f"{prefix}-reorder-lbl",
                label_text="Column order",
            ),
        ],
    )

    # ── Cast ─────────────────────────────────────────────────────────────
    cast_section = html.Div(
        id=f"{prefix}-cast-section",
        style={"display": "none"},
        children=[
            formgen.form_row(
                "cast_column",
                formgen.make_dropdown(f"{prefix}-cast-col-dd", col_opts, None),
                "Column whose data type will be changed.",
                label_id=f"{prefix}-cast-col-lbl",
                label_text="Column",
            ),
            formgen.form_row(
                "cast_dtype",
                formgen.make_dropdown(
                    f"{prefix}-cast-dtype-dd",
                    [{"label": d, "value": d} for d in ops.CAST_DTYPES],
                    None,
                ),
                "Target dtype. Use str for text, bool to convert 0/1 integer flags.",
                label_id=f"{prefix}-cast-dtype-lbl",
                label_text="Dtype",
            ),
        ],
    )

    # ── Sort ─────────────────────────────────────────────────────────────
    sort_section = html.Div(
        id=f"{prefix}-sort-section",
        style={"display": "none"},
        children=[
            formgen.form_row(
                "sort_column",
                formgen.make_dropdown(f"{prefix}-sort-col-dd", col_opts, None),
                "Column to sort by.",
                label_id=f"{prefix}-sort-col-lbl",
                label_text="Column",
            ),
            formgen.form_row(
                "sort_direction",
                formgen.make_dropdown(
                    f"{prefix}-sort-dir-dd",
                    [{"label": "Ascending", "value": "ascending"},
                     {"label": "Descending", "value": "descending"}],
                    "ascending",
                ),
                "Sort direction.",
                label_id=f"{prefix}-sort-dir-lbl",
                label_text="Direction",
            ),
        ],
    )

    # ── Merge ────────────────────────────────────────────────────────────
    merge_section = html.Div(
        id=f"{prefix}-merge-section",
        style={"display": "none"},
        children=[
            formgen.form_row(
                "right_table",
                formgen.make_dropdown(f"{prefix}-merge-right-dd", [], None),
                "Second (right) table to merge with the selected entry.",
                label_id=f"{prefix}-merge-right-lbl",
                label_text="Right table",
            ),
            formgen.form_row(
                "key_columns",
                formgen.make_dropdown(
                    f"{prefix}-merge-keys-dd", [], None, clearable=True, multi=True,
                ),
                "Columns present in both tables to join on.",
                label_id=f"{prefix}-merge-keys-lbl",
                label_text="Key columns",
            ),
            formgen.form_row(
                "join_type",
                formgen.make_dropdown(
                    f"{prefix}-merge-how-dd",
                    [{"label": h.capitalize(), "value": h} for h in ops.MERGE_HOW],
                    "inner",
                ),
                "inner keeps only matched rows; left/right keep all rows from one side; outer keeps all.",
                label_id=f"{prefix}-merge-how-lbl",
                label_text="Join type",
            ),
            html.Div(
                id=f"{prefix}-merge-report",
                style={**styles.HINT, "marginTop": styles.FORM_ROW_GAP},
            ),
        ],
    )

    # ── Concat ───────────────────────────────────────────────────────────
    concat_section = html.Div(
        id=f"{prefix}-concat-section",
        style={"display": "none"},
        children=[
            formgen.form_row(
                "additional_tables",
                formgen.make_dropdown(
                    f"{prefix}-concat-dd", [], None, clearable=True, multi=True,
                ),
                "Tables to stack below the selected entry. Mismatched columns become NaN.",
                label_id=f"{prefix}-concat-lbl",
                label_text="Extra tables",
            ),
            formgen.form_row(
                "source_label_column",
                dbc.Input(
                    id=f"{prefix}-concat-label-col",
                    type="text",
                    placeholder="source",
                    value="source",
                ),
                "Name of the new column that records which table each row came from.",
                label_id=f"{prefix}-concat-label-col-lbl",
                label_text="Label column",
            ),
        ],
    )

    # ── Positional merge ─────────────────────────────────────────────────
    positional_merge_section = html.Div(
        id=f"{prefix}-positional_merge-section",
        style={"display": "none"},
        children=[
            html.Div(
                "⚠ Positional merge joins row N of the left table with row N of the right "
                "table by index — only valid when both tables share the same row order and "
                "have not been sorted or filtered independently.",
                style={**styles.HINT, "marginBottom": styles.FORM_ROW_GAP},
            ),
            formgen.form_row(
                "right_table",
                formgen.make_dropdown(f"{prefix}-pos-merge-right-dd", [], None),
                "Table to place side-by-side with the selected entry (same row count required).",
                label_id=f"{prefix}-pos-merge-right-lbl",
                label_text="Right table",
            ),
            html.Div(id=f"{prefix}-pos-merge-report",
                     style={**styles.HINT, "marginTop": styles.FORM_ROW_GAP}),
        ],
    )

    # ── Assign column ────────────────────────────────────────────────────
    assign_column_section = html.Div(
        id=f"{prefix}-assign_column-section",
        style={"display": "none"},
        children=[
            formgen.form_row(
                "copy_from",
                formgen.make_dropdown(f"{prefix}-assign-from-dd", [_THIS_TABLE_OPT], _THIS_TABLE, clearable=False),
                "Table the values come from: the selected entry itself, or another table "
                "(not offered for a motl: use Send to motl for that).",
                label_id=f"{prefix}-assign-from-lbl",
                label_text="Copy from",
            ),
            html.Div(
                id=f"{prefix}-assign-within",
                children=[
                    formgen.form_row(
                        "source_column",
                        formgen.make_dropdown(f"{prefix}-assign-src-col-dd", [], None),
                        "Column of the selected entry whose values are copied.",
                        label_id=f"{prefix}-assign-src-col-lbl",
                        label_text="Source column",
                    ),
                    formgen.form_row(
                        "dest_column",
                        formgen.make_dropdown(f"{prefix}-assign-dst-col-dd", [], None),
                        "Column of the same entry that receives the values, row by row.",
                        label_id=f"{prefix}-assign-dst-col-lbl",
                        label_text="Destination column",
                    ),
                ],
            ),
            html.Div(
                id=f"{prefix}-assign-cross",
                style={"display": "none"},
                children=[
                    formgen.form_row(
                        "match_source_on",
                        formgen.make_dropdown(f"{prefix}-assign-match-src-dd", [_ROW_POSITION_OPT], _ROW_POSITION,
                                              clearable=False),
                        "Column of the other table whose values are looked up in the column below, "
                        "or row position to match row by row (both need the same number of rows).",
                        label_id=f"{prefix}-assign-match-src-lbl",
                        label_text="Match source on",
                    ),
                    html.Div(
                        formgen.form_row(
                            "match_this_on",
                            formgen.make_dropdown(f"{prefix}-assign-match-dst-dd", [], None, clearable=False),
                            "Column of the selected entry matched against the source column above.",
                            label_id=f"{prefix}-assign-match-dst-lbl",
                            label_text="Match this table on",
                        ),
                        id=f"{prefix}-assign-match-dst-row",
                        style={"display": "none"},
                    ),
                    html.Label("Column pairs (source → destination):",
                               style={"fontSize": styles.FONT_SM, "fontWeight": 600, "marginBottom": "0.2rem"}),
                    html.Div([column_pair_row(f"{prefix}-assign", 0, [], [])], id=f"{prefix}-assign-pairs"),
                    dbc.Button("Add pair", id=f"{prefix}-assign-add-pair-btn", color=styles.BTN_NEUTRAL,
                               size="sm", n_clicks=0),
                    html.Div(
                        formgen.form_row(
                            "unmatched_rows",
                            dbc.Input(id=f"{prefix}-assign-fill", type="text", placeholder="NaN"),
                            "Value written to rows with no matching source row: a number, or empty for NaN.",
                            label_id=f"{prefix}-assign-fill-lbl",
                            label_text="Unmatched rows",
                        ),
                        id=f"{prefix}-assign-fill-row",
                        style={"display": "none", "marginTop": styles.FORM_ROW_GAP},
                    ),
                ],
            ),
        ],
    )

    # ── Footer ───────────────────────────────────────────────────────────
    if working_copy_mode:
        # In working-copy mode the Apply button previews the op on the copy;
        # commit actions live in the separate section added by pdatapool.
        footer = html.Div([
            html.Div(
                dbc.Button(
                    "Apply to working copy",
                    id=f"{prefix}-apply-btn",
                    color=styles.BTN_SECONDARY,
                    size="sm",
                    title="Apply this operation to the working copy — not committed until you click 'Apply to original'.",
                ),
                style={"marginTop": styles.SECTION_GAP},
            ),
            html.Div(id=f"{prefix}-status", style={**styles.HINT, "marginTop": styles.FORM_ROW_GAP}),
            dcc.Store(id=f"{prefix}-wc-changed", data=None),
        ])
    else:
        footer = html.Div([
            dbc.Checklist(
                id=f"{prefix}-create-new",
                options=[{
                    "label": "Create as new table",
                    "value": "yes",
                }],
                value=[],
                style={"marginBottom": styles.FORM_ROW_GAP},
            ),
            dbc.Checklist(
                id=f"{prefix}-add-as-motl",
                options=[{
                    "label": "Add result to motl pool (requires all 20 motl columns)",
                    "value": "yes",
                }],
                value=[],
            ),
            html.Div(
                dbc.Button(
                    "Apply",
                    id=f"{prefix}-apply-btn",
                    color=styles.BTN_PRIMARY,
                    size="sm",
                ),
                style={"marginTop": styles.SECTION_GAP},
            ),
            html.Div(id=f"{prefix}-status", style={**styles.HINT, "marginTop": styles.FORM_ROW_GAP}),
        ])

    return html.Div([
        source_picker,
        html.Hr(style={"margin": f"{styles.SECTION_GAP} 0"}),
        header,
        html.Hr(style={"margin": f"{styles.SECTION_GAP} 0"}),
        derive_section,
        rename_section,
        drop_section,
        reorder_section,
        cast_section,
        sort_section,
        merge_section,
        concat_section,
        positional_merge_section,
        assign_column_section,
        html.Hr(style={"margin": f"{styles.SECTION_GAP} 0"}),
        footer,
    ])


# ── Helpers ────────────────────────────────────────────────────────────────────

def _fetch_df(ref: dict) -> "pd.DataFrame":
    """Fetch the source DataFrame from the motl pool or data pool.

    Raises ``ValueError`` when the entry cannot be fetched or is not a DataFrame.
    """
    import pandas as pd
    if not ref:
        raise ValueError("No source entry selected.")
    if "motl_id" in ref:
        from cryocat.app.pool import get_rows
        df = get_rows(ref["motl_id"])
        if not isinstance(df, pd.DataFrame):
            raise ValueError(f"Motl pool entry {ref['motl_id']!r} is not a DataFrame.")
        return df
    if "data_id" in ref:
        df = dp_module.get_payload(ref["data_id"])
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Selected data pool entry is not a DataFrame.")
        return df
    raise ValueError(f"Unknown ref format: {ref!r}")


def _src_label(
    ref: dict | None,
    pool_registry: dict | None,
    dp_registry: dict | None,
) -> str:
    return entrypicker.ref_label(ref, pool_registry, dp_registry)


def _source_kind_reader(
    src_ref: dict,
    dp_registry: dict | None,
) -> tuple[str, str]:
    """Return (source_kind, source_reader) for W4 validation."""
    if "motl_id" in src_ref:
        return "motl", ""
    data_id = src_ref.get("data_id", "")
    reader = (dp_registry or {}).get(data_id, {}).get("reader", "")
    return "data", reader


def _motl_rows_target(motl_id: str) -> str | None:
    """Script target ``motl_N.df`` for a result that replaces pool motl *motl_id*.

    ``None`` when the motl has no script variable (its producer is unknown).
    """
    from cryocat.app import provenance as _prov
    var = _prov.var_for(motl_id)
    return f"{var}.df" if var else None


def _source_table_target(ref: dict) -> str | None:
    """Script name of the table of source *ref*: ``motl_N.df`` for a pool motl, the data entry's name otherwise.

    ``None`` when the source has no script name.
    """
    if "motl_id" in ref:
        return _motl_rows_target(ref["motl_id"])
    from cryocat.app import provenance as _prov
    try:
        return _prov.var_for_obj(dp_module.get_payload(ref["data_id"]))
    except dp_module.DataPayloadMissing:
        return None


def _require_motl_columns(df: "pd.DataFrame") -> None:
    """Raise when *df* lacks motl columns, so it cannot replace a pool motl."""
    ok, missing = ops.satisfies_motl_schema(df)
    if not ok:
        raise ValueError(
            "Replace requires the result to keep all motl columns. "
            f"Missing: {', '.join(missing[:5])}{'…' if len(missing) > 5 else ''}."
        )


def _replace_source_motl(state, motl_id: str, df: "pd.DataFrame"):
    """Replace the rows of pool motl *motl_id* with *df*; return the new PoolState.

    Call right after the recorded operation that produced *df* with
    ``assign_to=_motl_rows_target(motl_id)``: that step becomes the motl's
    producer, so later steps that use ``motl_N`` see the new rows.
    """
    from cryocat.app import provenance as _prov
    from cryocat.app import session as _session
    state = replace_motl_rows(state, motl_id, df)
    if _motl_rows_target(motl_id):
        _prov.record(motl_id, _session.last_seq())
    return state


def _execute_operation(
    op: str,
    src_df: "pd.DataFrame",
    src_label: str,
    *,
    pool_registry: "dict | None",
    dp_registry: "dict | None",
    derive_name: "str | None" = None,
    derive_expr: "str | None" = None,
    rename_map_text: "str | None" = None,
    drop_cols: "list | None" = None,
    reorder_cols: "list | None" = None,
    cast_col: "str | None" = None,
    cast_dtype: "str | None" = None,
    merge_right_val: "str | None" = None,
    merge_keys: "list | None" = None,
    merge_how: "str | None" = None,
    concat_extra_vals: "list | None" = None,
    concat_label_col: "str | None" = None,
    pos_merge_right_val: "str | None" = None,
    assign_src_col: "str | None" = None,
    assign_dst_col: "str | None" = None,
    assign_from: "str | None" = None,
    assign_match_src: "str | None" = None,
    assign_match_dst: "str | None" = None,
    assign_pair_src: "list | None" = None,
    assign_pair_dst: "list | None" = None,
    assign_fill: "str | None" = None,
    sort_col: "str | None" = None,
    sort_dir: "str | None" = None,
    assign_to: "str | None" = None,
    check=None,
) -> "tuple[pd.DataFrame | None, str | None, str]":
    """Apply a table operation; return (result_df, extra_msg, error).

    Each op is logged via run_operation, its result bound to *assign_to* when
    given and recorded only when *check* accepts it.
    """
    import pandas as pd

    def _run(fn, kwargs):
        # A recorded operation is made of pandas calls; its last one is bound to *assign_to*.
        return fn(**kwargs, run=run_recorded, assign_to=assign_to, check=check)

    try:
        if op == "derive":
            if not derive_name or not derive_expr:
                return None, None, "Provide both a column name and an expression."
            result_df = _run(
                ops.derive_column,
                {"name": derive_name, "expression": derive_expr, "df": src_df},
            )
        elif op == "rename":
            mapping = ops.parse_rename_pairs(rename_map_text or "")
            if not mapping:
                return None, None, "Enter at least one old_col=new_col pair."
            result_df = _run(ops.rename_columns, {"mapping": mapping, "df": src_df})
        elif op == "drop":
            if not drop_cols:
                return None, None, "Select at least one column to drop."
            result_df = _run(
                ops.drop_columns, {"columns": list(drop_cols), "df": src_df}
            )
        elif op == "reorder":
            if not reorder_cols:
                return None, None, "Select at least one column to lead the order."
            result_df = _run(
                ops.reorder_columns, {"order": list(reorder_cols), "df": src_df}
            )
        elif op == "cast":
            if not cast_col or not cast_dtype:
                return None, None, "Select a column and a target dtype."
            result_df = _run(
                ops.cast_column, {"column": cast_col, "dtype": cast_dtype, "df": src_df}
            )
        elif op == "merge":
            if not merge_right_val or not merge_keys or not merge_how:
                return None, None, "Select a right table, at least one key column, and join type."
            right_ref = entrypicker.decode_value(merge_right_val)
            try:
                right_df = _fetch_df(right_ref)
            except Exception as exc:
                return None, None, f"Cannot load right table: {exc}"
            left_n, right_n = len(src_df), len(right_df)
            result_df = _run(
                ops.merge_tables,
                {"on": list(merge_keys), "how": merge_how,
                 "left": src_df, "right": right_df},
            )
            extra_msg = ops.merge_post_report(left_n, right_n, len(result_df), merge_how)
            return result_df, extra_msg, ""
        elif op == "concat":
            extra_vals = list(concat_extra_vals or [])
            if not extra_vals:
                return None, None, "Select at least one extra table."
            extra_frames, extra_labels = [], []
            for ev in extra_vals:
                er = entrypicker.decode_value(ev)
                try:
                    ef = _fetch_df(er)
                except Exception as exc:
                    return None, None, f"Cannot load extra table: {exc}"
                extra_frames.append(ef)
                extra_labels.append(entrypicker.ref_label(er, pool_registry, dp_registry))
            lbl_col = (concat_label_col or "").strip() or "source"
            all_frames = [src_df] + extra_frames
            all_labels = [src_label] + extra_labels
            result_df = _run(
                ops.concat_tables,
                {"labels": all_labels, "label_column": lbl_col, "frames": all_frames},
            )
            extra_msg = ops.concat_nan_report(result_df, len(all_frames))
            return result_df, extra_msg, ""
        elif op == "positional_merge":
            if not pos_merge_right_val:
                return None, None, "Select a right table."
            right_ref = entrypicker.decode_value(pos_merge_right_val)
            try:
                right_df = _fetch_df(right_ref)
            except Exception as exc:
                return None, None, f"Cannot load right table: {exc}"
            result_df = _run(
                ops.positional_merge,
                {"left": src_df, "right": right_df},
            )
            extra_msg = (
                f"Merged {len(src_df):,} rows × {len(src_df.columns)} cols + "
                f"{len(right_df.columns)} cols → {len(result_df.columns)} cols total."
            )
            return result_df, extra_msg, ""
        elif op == "assign_column" and assign_from and assign_from != _THIS_TABLE:
            # From another table into this one: matched as Send to motl matches.
            pairs = [(s, d) for s, d in zip(assign_pair_src or [], assign_pair_dst or []) if s and d]
            if not pairs:
                return None, None, "Choose at least one source and destination column pair."
            right_ref = entrypicker.decode_value(assign_from)
            try:
                right_df = _fetch_df(right_ref)
            except Exception as exc:
                return None, None, f"Cannot load the source table: {exc}"
            by_row = (assign_match_src or _ROW_POSITION) == _ROW_POSITION
            if not by_row and not assign_match_dst:
                return None, None, "Select the column of this table to match on."
            fill_value, fill_err = (float("nan"), None) if by_row else _parse_fill_value(assign_fill)
            if fill_err:
                return None, None, fill_err
            result_df = _run(
                ops.assign_matched,
                {"left": src_df, "right": right_df, "pairs": pairs,
                 "left_key": None if by_row else assign_match_dst,
                 "right_key": None if by_row else assign_match_src,
                 "fill_value": fill_value},
            )
            from_label = entrypicker.ref_label(right_ref, pool_registry, dp_registry)
            how = "row by row" if by_row else f"{assign_match_src} = {assign_match_dst}"
            return result_df, f"Copied {len(pairs)} column(s) from {from_label}, matched {how}.", ""
        elif op == "assign_column":
            if not assign_src_col or not assign_dst_col:
                return None, None, "Select a source column and a destination column."
            result_df = _run(
                ops.assign_column,
                {"df": src_df, "src_col": assign_src_col, "dst_col": assign_dst_col},
            )
        elif op == "sort":
            if not sort_col:
                return None, None, "Select a column to sort by."
            result_df = _run(
                ops.sort_rows,
                {"df": src_df, "column": sort_col, "ascending": sort_dir != "descending"},
            )
        else:
            return None, None, f"Unknown operation: {op!r}."
    except Exception as exc:
        return None, None, f"Operation failed: {exc}"

    if result_df is None:
        return None, None, "Operation returned no result."
    return result_df, None, ""


def _copy_from_options(ref: dict | None, pool_registry: dict | None, dp_registry: dict | None) -> list[dict]:
    """The "Copy from" choices of the assign form: this table, and for a table that is not a motl, every other table.

    Writing another table's values into a motl is the job of Send to motl.
    """
    if not ref or "motl_id" in ref:
        return [_THIS_TABLE_OPT]
    this = f"data:{ref.get('data_id')}"
    others = [{"label": meta.get("label", mid), "value": f"motl:{mid}"} for mid, meta in (pool_registry or {}).items()]
    others += [
        {"label": meta.get("label", did), "value": f"data:{did}"}
        for did, meta in dp_module.clean_registry(dp_registry).items()
        if meta.get("kind") in ("dataframe", None) and f"data:{did}" != this
    ]
    return [_THIS_TABLE_OPT, *others]


def _apply_wc_op(
    op, label_val,
    derive_name, derive_expr,
    rename_map_text, drop_cols, reorder_cols,
    cast_col, cast_dtype,
    merge_right_val, merge_keys, merge_how,
    concat_extra_vals, concat_label_col,
    pos_merge_right_val,
    assign_src_col, assign_dst_col,
    assign_from, assign_match_src, assign_match_dst, assign_pair_src, assign_pair_dst, assign_fill,
    sort_col, sort_dir,
    src_ref, pool_reg, dp_reg,
):
    """Working-copy apply logic — extracted for thin-callback compliance."""
    from cryocat.app.suite.pages import _wcopy as _wc
    _no = no_update
    source_id = _wc.source_id_for_ref(src_ref)
    if source_id is None:
        return _no, "Cannot determine source id."
    if not _wc.has_copy(source_id):
        try:
            source_df = _fetch_df(src_ref)
        except Exception as exc:
            return _no, f"Cannot load source: {exc}"
        source_kind, source_reader = _source_kind_reader(src_ref, dp_reg)
        _wc.init_copy(source_id, source_df, source_n_rows=len(source_df),
                      source_kind=source_kind, source_reader=source_reader,
                      script_name=_source_table_target(src_ref))
    base_df = _wc.get_copy(source_id)
    src_label = _src_label(src_ref, pool_reg, dp_reg)
    # Recorded, so the table "Apply to original" or "Create new table" commits can be rebuilt from
    # the record; kept aside until then, so a discarded copy leaves nothing in the record.
    with _wc.holding_ops(source_id):
        result_df, extra_msg, err = _execute_operation(
            op, base_df, src_label,
            pool_registry=pool_reg, dp_registry=dp_reg,
            derive_name=derive_name, derive_expr=derive_expr,
            rename_map_text=rename_map_text, drop_cols=drop_cols,
            reorder_cols=reorder_cols, cast_col=cast_col, cast_dtype=cast_dtype,
            merge_right_val=merge_right_val, merge_keys=merge_keys,
            merge_how=merge_how, concat_extra_vals=concat_extra_vals,
            concat_label_col=concat_label_col,
            pos_merge_right_val=pos_merge_right_val,
            assign_src_col=assign_src_col, assign_dst_col=assign_dst_col,
            assign_from=assign_from, assign_match_src=assign_match_src, assign_match_dst=assign_match_dst,
            assign_pair_src=assign_pair_src, assign_pair_dst=assign_pair_dst, assign_fill=assign_fill,
            sort_col=sort_col, sort_dir=sort_dir,
        )
    if err:
        return _no, err
    if result_df is None:
        return _no, "Operation returned no result."
    ops_count = _wc.apply_op(source_id, result_df)
    dp_module.set_view_df_direct(result_df, source_id)
    status_parts = [
        f"Result: {len(result_df):,} rows × {len(result_df.columns)} cols.",
        f"[{ops_count} op{'s' if ops_count != 1 else ''} pending]",
    ]
    if extra_msg:
        status_parts.append(extra_msg)
    return {"source_id": source_id, "ops_count": ops_count}, "  ".join(status_parts)


# ── Callbacks ──────────────────────────────────────────────────────────────────

def register_table_editor_callbacks(
    app,
    prefix: str,
    *,
    multi_source: bool = False,
    working_copy_mode: bool = False,
) -> None:
    """Wire all table editor callbacks.

    When ``working_copy_mode=False`` (default — modal path): Apply writes
    directly to the motl / data pools and is recorded via run_operation.

    When ``working_copy_mode=True`` (Tables tab): Apply writes to a
    server-side working copy and is NOT recorded — each op is a preview.
    Commit actions (Apply to original / Create new table / Discard) are registered
    separately by the page that mounts the editor in this mode.

    Non-wc mode outputs:
    - ``ids.POOL_REGISTRY / POOL_META / POOL_NEXT_ID`` when the result is a
      motl (source was motl + schema satisfied, or data source + "Add as motl").
    - ``ids.DATA_POOL_REGISTRY / DATA_POOL_NEXT_ID`` for data results.
    - ``ids.DATA_POOL_SELECTED`` to advance the data pool viewer to the new entry.
    """
    # Register entry picker callbacks (populates options from both pools)
    entrypicker.register_entry_picker_callbacks(app, f"{prefix}-src")

    # ── 1. Show / hide operation sections ────────────────────────────────
    section_style_outputs = [
        Output(f"{prefix}-{s}-section", "style", allow_duplicate=True)
        for s in _ALL_SECTIONS
    ]

    @app.callback(
        *section_style_outputs,
        Input(f"{prefix}-op-dd", "value"),
        prevent_initial_call=True,
    )
    def _on_op_select(op):
        return [
            {"display": "block"} if op == s else {"display": "none"}
            for s in _ALL_SECTIONS
        ]

    # ── 2. Update column dropdowns when source ref changes ────────────────
    @app.callback(
        Output(f"{prefix}-drop-dd",          "options", allow_duplicate=True),
        Output(f"{prefix}-reorder-dd",       "options", allow_duplicate=True),
        Output(f"{prefix}-cast-col-dd",      "options", allow_duplicate=True),
        Output(f"{prefix}-merge-keys-dd",    "options", allow_duplicate=True),
        Output(f"{prefix}-assign-src-col-dd","options", allow_duplicate=True),
        Output(f"{prefix}-assign-dst-col-dd","options"),
        Output(f"{prefix}-sort-col-dd",      "options", allow_duplicate=True),
        Output(f"{prefix}-assign-from-dd",   "options"),
        Output(f"{prefix}-assign-from-dd",   "value"),
        Output(f"{prefix}-assign-match-dst-dd", "options"),
        Input(f"{prefix}-src-ref",            "data"),
        State(ids.POOL_REGISTRY,              "data"),
        State(ids.DATA_POOL_REGISTRY,         "data"),
        prevent_initial_call=True,
    )
    def _on_source_change(ref, pool_reg, dp_reg):
        cols: list[str] = []
        if ref:
            try:
                df = _fetch_df(ref)
                cols = list(df.columns)
            except Exception:
                pass
        opts = [{"label": c, "value": c} for c in cols]
        return (opts, opts, opts, opts, opts, opts, opts,
                _copy_from_options(ref, pool_reg, dp_reg), _THIS_TABLE, opts)

    # ── 2b. Assign column: copying from another table ─────────────────────
    _pair_src_all = {"type": f"{prefix}-assign-val-col", "index": ALL}
    _pair_dst_all = {"type": f"{prefix}-assign-dst-col", "index": ALL}

    @app.callback(
        Output(f"{prefix}-assign-within", "style"),
        Output(f"{prefix}-assign-cross", "style"),
        Output(f"{prefix}-assign-match-src-dd", "options"),
        Output(f"{prefix}-assign-match-src-dd", "value"),
        Output(_pair_src_all, "options"),
        Output(_pair_dst_all, "options"),
        Input(f"{prefix}-assign-from-dd", "value"),
        State(f"{prefix}-assign-match-dst-dd", "options"),
        State(_pair_src_all, "id"),
        prevent_initial_call=True,
    )
    def _on_assign_from_change(from_val, this_opts, pair_ids):
        n = len(pair_ids)
        if not from_val or from_val == _THIS_TABLE:
            return {}, {"display": "none"}, [_ROW_POSITION_OPT], _ROW_POSITION, [[]] * n, [this_opts or []] * n
        try:
            cols = list(_fetch_df(entrypicker.decode_value(from_val)).columns)
        except Exception:
            cols = []
        src_opts = [{"label": c, "value": c} for c in cols]
        return ({"display": "none"}, {}, [_ROW_POSITION_OPT, *src_opts], _ROW_POSITION,
                [src_opts] * n, [this_opts or []] * n)

    # A new pair row offers the columns the others offer.
    @app.callback(
        Output(f"{prefix}-assign-pairs", "children"),
        Input(f"{prefix}-assign-add-pair-btn", "n_clicks"),
        State(f"{prefix}-assign-match-src-dd", "options"),
        State(f"{prefix}-assign-match-dst-dd", "options"),
        State(_pair_src_all, "id"),
        prevent_initial_call=True,
    )
    def _add_assign_pair(_n, match_opts, this_opts, pair_ids):
        src_opts = [o for o in (match_opts or []) if o.get("value") != _ROW_POSITION]
        rows = Patch()
        rows.append(column_pair_row(f"{prefix}-assign", max((i["index"] for i in pair_ids), default=-1) + 1,
                                    src_opts, this_opts or []))
        return rows

    # Matching by a column shows the column of this table and the value for unmatched rows.
    app.clientside_callback(
        """function(val) {
            var show = (val && val !== '__row_position__') ? {} : {"display": "none"};
            return [show, show];
        }""",
        Output(f"{prefix}-assign-match-dst-row", "style"),
        Output(f"{prefix}-assign-fill-row", "style"),
        Input(f"{prefix}-assign-match-src-dd", "value"),
        prevent_initial_call=True,
    )

    # ── 3. Populate merge / concat secondary pickers (multi_source) ───────
    if multi_source:
        @app.callback(
            Output(f"{prefix}-merge-right-dd", "options"),
            Output(f"{prefix}-concat-dd",      "options"),
            Input(ids.POOL_REGISTRY,      "data"),
            Input(ids.DATA_POOL_REGISTRY, "data"),
            State(f"{prefix}-src-ref",    "data"),
            prevent_initial_call=False,
        )
        def _on_registry_change(pool_reg, dp_reg, src_ref):
            # Build combined options from both pools, excluding the source
            src_key = None
            if src_ref:
                if "motl_id" in src_ref:
                    src_key = f"motl:{src_ref['motl_id']}"
                elif "data_id" in src_ref:
                    src_key = f"data:{src_ref['data_id']}"

            opts: list[dict] = []
            for mid, meta in (pool_reg or {}).items():
                v = f"motl:{mid}"
                if v != src_key:
                    opts.append({"label": meta.get("label", mid), "value": v})
            for did, meta in dp_module.clean_registry(dp_reg).items():
                if meta.get("kind") not in ("dataframe", None):
                    continue
                v = f"data:{did}"
                if v != src_key:
                    opts.append({"label": meta.get("label", did), "value": v})
            return opts, opts

        @app.callback(
            Output(f"{prefix}-merge-keys-dd", "options"),
            Output(f"{prefix}-merge-report",  "children"),
            Input(f"{prefix}-merge-right-dd", "value"),
            State(f"{prefix}-src-ref",         "data"),
            State(ids.POOL_REGISTRY,           "data"),
            State(ids.DATA_POOL_REGISTRY,      "data"),
            prevent_initial_call=True,
        )
        def _on_right_change(right_val, src_ref, pool_reg, dp_reg):
            import pandas as pd
            if not right_val or not src_ref:
                return [], ""
            right_ref = entrypicker.decode_value(right_val)
            try:
                src_df   = _fetch_df(src_ref)
                right_df = _fetch_df(right_ref)
            except Exception as exc:
                return [], str(exc)
            common = sorted(set(src_df.columns) & set(right_df.columns))
            opts = [{"label": c, "value": c} for c in common]
            if not common:
                return [], "No shared columns between the two tables."
            report = ops.merge_pre_report(src_df, right_df, common)
            msg = (
                f"Left: {report['left_n']:,} rows · "
                f"right: {report['right_n']:,} rows · "
                f"{report['matching_keys']:,} matching key value(s)."
            )
            return opts, msg

    # ── 3b. Populate the positional-merge right-table picker ────────────────
    if multi_source:
        @app.callback(
            Output(f"{prefix}-pos-merge-right-dd", "options"),
            Input(ids.POOL_REGISTRY,      "data"),
            Input(ids.DATA_POOL_REGISTRY, "data"),
            State(f"{prefix}-src-ref",    "data"),
            prevent_initial_call=False,
        )
        def _on_registry_change_pos(pool_reg, dp_reg, src_ref):
            src_key = None
            if src_ref:
                if "motl_id" in src_ref:
                    src_key = f"motl:{src_ref['motl_id']}"
                elif "data_id" in src_ref:
                    src_key = f"data:{src_ref['data_id']}"
            opts: list[dict] = []
            for mid, meta in (pool_reg or {}).items():
                v = f"motl:{mid}"
                if v != src_key:
                    opts.append({"label": meta.get("label", mid), "value": v})
            for did, meta in dp_module.clean_registry(dp_reg).items():
                if meta.get("kind") not in ("dataframe", None):
                    continue
                v = f"data:{did}"
                if v != src_key:
                    opts.append({"label": meta.get("label", did), "value": v})
            return opts

        @app.callback(
            Output(f"{prefix}-pos-merge-report", "children"),
            Input(f"{prefix}-pos-merge-right-dd", "value"),
            State(f"{prefix}-src-ref",             "data"),
            prevent_initial_call=True,
        )
        def _on_pos_merge_right_change(right_val, src_ref):
            if not right_val or not src_ref:
                return ""
            right_ref = entrypicker.decode_value(right_val)
            try:
                src_df   = _fetch_df(src_ref)
                right_df = _fetch_df(right_ref)
            except Exception as exc:
                return str(exc)
            if len(src_df) != len(right_df):
                return (
                    f"⚠ Row count mismatch: left has {len(src_df):,} rows, "
                    f"right has {len(right_df):,} rows. Positional merge requires equal counts."
                )
            return f"Left: {len(src_df):,} rows · right: {len(right_df.columns)} cols → {len(src_df.columns) + len(right_df.columns)} cols total."

    # ── 4a. Apply — working-copy path (Tables tab) ───────────────────────
    if working_copy_mode:
        @app.callback(
            # allow_duplicate: pdatapool also writes this store for commit actions
            Output(f"{prefix}-wc-changed", "data", allow_duplicate=True),
            Output(f"{prefix}-status", "children", allow_duplicate=True),
            Input(f"{prefix}-apply-btn", "n_clicks"),
            State(f"{prefix}-op-dd",              "value"),
            State(f"{prefix}-label",              "value"),
            State(f"{prefix}-derive-name",        "value"),
            State(f"{prefix}-derive-expr",        "value"),
            State(f"{prefix}-rename-map",         "value"),
            State(f"{prefix}-drop-dd",            "value"),
            State(f"{prefix}-reorder-dd",         "value"),
            State(f"{prefix}-cast-col-dd",        "value"),
            State(f"{prefix}-cast-dtype-dd",      "value"),
            State(f"{prefix}-merge-right-dd",     "value"),
            State(f"{prefix}-merge-keys-dd",      "value"),
            State(f"{prefix}-merge-how-dd",       "value"),
            State(f"{prefix}-concat-dd",          "value"),
            State(f"{prefix}-concat-label-col",   "value"),
            State(f"{prefix}-pos-merge-right-dd", "value"),
            State(f"{prefix}-assign-src-col-dd",  "value"),
            State(f"{prefix}-assign-dst-col-dd",  "value"),
            State(f"{prefix}-assign-from-dd", "value"),
            State(f"{prefix}-assign-match-src-dd", "value"),
            State(f"{prefix}-assign-match-dst-dd", "value"),
            State({"type": f"{prefix}-assign-val-col", "index": ALL}, "value"),
            State({"type": f"{prefix}-assign-dst-col", "index": ALL}, "value"),
            State(f"{prefix}-assign-fill", "value"),
            State(f"{prefix}-sort-col-dd",         "value"),
            State(f"{prefix}-sort-dir-dd",         "value"),
            State(f"{prefix}-src-ref",            "data"),
            State(ids.POOL_REGISTRY,              "data"),
            State(ids.DATA_POOL_REGISTRY,         "data"),
            prevent_initial_call=True,
        )
        def _on_apply_wc(
            _n, op, label_val,
            derive_name, derive_expr,
            rename_map_text, drop_cols, reorder_cols,
            cast_col, cast_dtype,
            merge_right_val, merge_keys, merge_how,
            concat_extra_vals, concat_label_col,
            pos_merge_right_val,
            assign_src_col, assign_dst_col,
            assign_from, assign_match_src, assign_match_dst, assign_pair_src, assign_pair_dst, assign_fill,
            sort_col, sort_dir,
            src_ref, pool_reg, dp_reg,
        ):
            _no = no_update
            if not op:
                return _no, "Select an operation first."
            if not src_ref:
                return _no, "Select a source entry from the picker."
            return _apply_wc_op(
                op, label_val, derive_name, derive_expr,
                rename_map_text, drop_cols, reorder_cols,
                cast_col, cast_dtype, merge_right_val, merge_keys, merge_how,
                concat_extra_vals, concat_label_col,
                pos_merge_right_val,
                assign_src_col, assign_dst_col,
                assign_from, assign_match_src, assign_match_dst, assign_pair_src, assign_pair_dst, assign_fill,
                sort_col, sort_dir,
                src_ref, pool_reg, dp_reg,
            )

        return  # ── working-copy mode: no pool-writing Apply registered ──

    # ── 4b. Apply — direct / modal path ──────────────────────────────────
    @app.callback(
        # allow_duplicate: many callbacks write POOL_REGISTRY (pmotl, motlsidebar, …)
        Output(ids.POOL_REGISTRY, "data", allow_duplicate=True),
        # allow_duplicate: same writers as POOL_REGISTRY
        Output(ids.POOL_META, "data", allow_duplicate=True),
        # allow_duplicate: same writers as POOL_REGISTRY
        Output(ids.POOL_NEXT_ID, "data", allow_duplicate=True),
        # allow_duplicate: _mutate in pdatapool.py also writes DATA_POOL_REGISTRY
        Output(ids.DATA_POOL_REGISTRY, "data", allow_duplicate=True),
        # allow_duplicate: same as DATA_POOL_REGISTRY
        Output(ids.DATA_POOL_NEXT_ID, "data", allow_duplicate=True),
        # allow_duplicate: _mutate in pdatapool.py also writes DATA_POOL_SELECTED
        Output(ids.DATA_POOL_SELECTED, "data", allow_duplicate=True),
        Output(f"{prefix}-status", "children"),
        Input(f"{prefix}-apply-btn", "n_clicks"),
        # ── op + common fields ──
        State(f"{prefix}-op-dd",    "value"),
        State(f"{prefix}-label",    "value"),
        # ── per-op fields ──
        State(f"{prefix}-derive-name",      "value"),
        State(f"{prefix}-derive-expr",      "value"),
        State(f"{prefix}-rename-map",       "value"),
        State(f"{prefix}-drop-dd",          "value"),
        State(f"{prefix}-reorder-dd",       "value"),
        State(f"{prefix}-cast-col-dd",      "value"),
        State(f"{prefix}-cast-dtype-dd",    "value"),
        State(f"{prefix}-merge-right-dd",    "value"),
        State(f"{prefix}-merge-keys-dd",     "value"),
        State(f"{prefix}-merge-how-dd",      "value"),
        State(f"{prefix}-concat-dd",         "value"),
        State(f"{prefix}-concat-label-col",  "value"),
        State(f"{prefix}-pos-merge-right-dd","value"),
        State(f"{prefix}-assign-src-col-dd", "value"),
        State(f"{prefix}-assign-dst-col-dd", "value"),
        State(f"{prefix}-assign-from-dd", "value"),
        State(f"{prefix}-assign-match-src-dd", "value"),
        State(f"{prefix}-assign-match-dst-dd", "value"),
        State({"type": f"{prefix}-assign-val-col", "index": ALL}, "value"),
        State({"type": f"{prefix}-assign-dst-col", "index": ALL}, "value"),
        State(f"{prefix}-assign-fill", "value"),
        State(f"{prefix}-sort-col-dd",       "value"),
        State(f"{prefix}-sort-dir-dd",       "value"),
        # ── pool states ──
        State(f"{prefix}-create-new",     "value"),
        State(f"{prefix}-add-as-motl",    "value"),
        State(f"{prefix}-src-ref",        "data"),
        State(ids.POOL_REGISTRY,          "data"),
        State(ids.POOL_META,              "data"),
        State(ids.POOL_NEXT_ID,           "data"),
        State(ids.DATA_POOL_REGISTRY,     "data"),
        State(ids.DATA_POOL_NEXT_ID,      "data"),
        prevent_initial_call=True,
    )
    def _on_apply(
        _n,
        op, label_val,
        derive_name, derive_expr,
        rename_map_text,
        drop_cols,
        reorder_cols,
        cast_col, cast_dtype,
        merge_right_val, merge_keys, merge_how,
        concat_extra_vals, concat_label_col,
        pos_merge_right_val,
        assign_src_col, assign_dst_col,
        assign_from, assign_match_src, assign_match_dst, assign_pair_src, assign_pair_dst, assign_fill,
        sort_col, sort_dir,
        create_new_val,
        add_as_motl_val,
        src_ref,
        pool_registry, pool_meta, pool_next_id,
        dp_registry, dp_next_id,
    ):
        from cryocat.app.pool import PoolState, insert_motl
        from cryocat.app.datapool import DataPoolState

        _no = no_update
        _fail = (_no, _no, _no, _no, _no, _no)

        if not op:
            return *_fail, "Select an operation first."
        if not src_ref:
            return *_fail, "Select a source entry from the picker."

        # ── Fetch source DataFrame ────────────────────────────────────────
        try:
            src_df = _fetch_df(src_ref)
        except Exception as exc:
            return *_fail, f"Cannot load source: {exc}"

        src_is_motl = "motl_id" in src_ref
        src_label   = _src_label(src_ref, pool_registry, dp_registry)

        # ── Apply operation (W6: through run_operation) ───────────────────
        op_kwargs = dict(
            pool_registry=pool_registry, dp_registry=dp_registry,
            derive_name=derive_name, derive_expr=derive_expr,
            rename_map_text=rename_map_text, drop_cols=drop_cols,
            reorder_cols=reorder_cols, cast_col=cast_col, cast_dtype=cast_dtype,
            merge_right_val=merge_right_val, merge_keys=merge_keys,
            merge_how=merge_how, concat_extra_vals=concat_extra_vals,
            pos_merge_right_val=pos_merge_right_val,
            assign_src_col=assign_src_col, assign_dst_col=assign_dst_col,
            assign_from=assign_from, assign_match_src=assign_match_src, assign_match_dst=assign_match_dst,
            assign_pair_src=assign_pair_src, assign_pair_dst=assign_pair_dst, assign_fill=assign_fill,
            concat_label_col=concat_label_col,
            sort_col=sort_col, sort_dir=sort_dir,
        )
        replace_motl = src_is_motl and "yes" not in (create_new_val or [])
        # Replacing a motl source binds the result to that motl's rows in the
        # record, and keeps (records) it only when it has every motl column:
        # a failed Replace records nothing.  The op runs once.
        result_df, extra_msg, err = _execute_operation(
            op, src_df, src_label,
            assign_to=_motl_rows_target(src_ref["motl_id"]) if replace_motl else None,
            check=_require_motl_columns if replace_motl else None,
            **op_kwargs,
        )
        if err:
            return *_fail, err
        if result_df is None:
            return *_fail, "Operation returned no result."

        # ── Determine result label ────────────────────────────────────────
        effective_label = (label_val or "").strip() or ops.suggested_label(src_label, op)

        # ── Build status ──────────────────────────────────────────────────
        status_parts = [f"Result: {len(result_df):,} rows × {len(result_df.columns)} cols."]
        if extra_msg:
            status_parts.append(extra_msg)

        # ── Schema check (W4) ─────────────────────────────────────────────
        schema_ok, missing_cols = ops.satisfies_motl_schema(result_df)
        add_motl_checked = "yes" in (add_as_motl_val or [])

        # ── Route result (W4) ─────────────────────────────────────────────
        def _insert_motl_pool(df, label):
            """Insert df into motl pool; return (new_pr, new_pm, new_pn, motl_id)."""
            p = PoolState.from_stores(pool_registry, pool_meta, pool_next_id)
            p, mid = insert_motl(
                p, df, label=label, motl_type="emmotl",
                extra=None, meta={}, source_path="", has_tab=True,
            )
            return (*p.to_stores(), mid)

        def _replace_in_motl_pool(motl_id, df):
            """Replace rows for an existing motl; return (new_pr, new_pm, new_pn)."""
            p = PoolState.from_stores(pool_registry, pool_meta, pool_next_id)
            p = _replace_source_motl(p, motl_id, df)
            return p.to_stores()

        def _insert_data_pool(df, label):
            """Insert df into data pool; return (new_dr, new_dn, data_id).

            A result of a data-pool entry keeps that entry's reader and motl links, so it
            is listed on the same page (an edited NN table stays an NN table).
            """
            ds = DataPoolState.from_stores(dp_registry, dp_next_id)
            src_entry = (dp_registry or {}).get(src_ref.get("data_id")) if not src_is_motl else None
            ds, did = dp_module.insert_entry(
                ds, df, label=label,
                reader=(src_entry or {}).get("reader") or "table_op",
                source_path="",
                motl_links=(src_entry or {}).get("motl_links"),
            )
            return (*ds.to_stores(), did)

        # Case 0: replace source entry in motl pool (same id, revision bumped);
        # the result was checked to keep the motl columns before it was recorded.
        if replace_motl:
            note = _pool.extra_columns_note(src_ref["motl_id"], result_df)
            new_pr, new_pm, new_pn = _replace_in_motl_pool(src_ref["motl_id"], result_df)
            status_parts.append(f"Replaced {src_ref['motl_id']} in place (revision bumped). {note}".strip())
            return new_pr, new_pm, new_pn, _no, _no, _no, "  ".join(status_parts)

        # Case 1: source is motl, create new entry, result satisfies schema → motl pool
        if src_is_motl and schema_ok:
            note = _pool.extra_columns_note(None, result_df)
            new_pr, new_pm, new_pn, mid = _insert_motl_pool(result_df, effective_label)
            status_parts.append(f"Saved as new motl {mid} in motl pool. {note}".strip())
            return new_pr, new_pm, new_pn, _no, _no, _no, "  ".join(status_parts)

        # Case 2: source is motl, result doesn't satisfy schema → data pool
        if src_is_motl and not schema_ok:
            new_dr, new_dn, did = _insert_data_pool(result_df, effective_label)
            status_parts.append(
                f"Missing motl columns ({', '.join(missing_cols[:5])}{'…' if len(missing_cols) > 5 else ''}); "
                f"saved as data entry {did}."
            )
            return _no, _no, _no, new_dr, new_dn, did, "  ".join(status_parts)

        # Case 3: source is data pool, "Add as motl" checked, schema fails
        if not src_is_motl and add_motl_checked and not schema_ok:
            new_dr, new_dn, did = _insert_data_pool(result_df, effective_label)
            status_parts.append(
                f"Cannot add to motl pool — missing: {', '.join(missing_cols[:5])}"
                f"{'…' if len(missing_cols) > 5 else ''}."
            )
            return _no, _no, _no, new_dr, new_dn, did, "  ".join(status_parts)

        # Case 4: source is data pool, "Add as motl" checked, schema ok → both
        if not src_is_motl and add_motl_checked and schema_ok:
            new_pr, new_pm, new_pn, mid = _insert_motl_pool(result_df, effective_label)
            new_dr, new_dn, did = _insert_data_pool(result_df, effective_label)
            status_parts.append(f"Added to motl pool as {mid}.")
            return new_pr, new_pm, new_pn, new_dr, new_dn, did, "  ".join(status_parts)

        # Case 5: source is data pool, no motl → data pool only
        new_dr, new_dn, did = _insert_data_pool(result_df, effective_label)
        if schema_ok:
            status_parts.append(
                "Result satisfies motl schema — enable 'Add to motl pool' to include it."
            )
        return _no, _no, _no, new_dr, new_dn, did, "  ".join(status_parts)
