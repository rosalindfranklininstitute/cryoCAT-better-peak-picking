"""Per-object dataframe results slot: static table, Save CSV, Send to editor.

One slot per object (surface or complex).  Switching the active object shows
that object's result; running again on the same object replaces it; other
objects' results are untouched.

Every result is one data-pool entry holding all its rows (:func:`adopt_result`);
the slot keeps only a reference to it, and everything here reads the full
entry (:func:`slot_df`).

``{prefix}-obj-results`` — dict store ``{object_id: slot_dict}`` owned by the
page; written by the page's run callback.
``{prefix}-slot-data``   — derived active-object slot, driven by this module.

Send-to-editor control pattern
    from ``motlsink.get_send_to_editor_button``
    (``cryocat/app/components/motlsink.py``),
    routed to the data pool instead of the motl pool.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
from dash import html, dcc, Input, Output, State, no_update
import dash_bootstrap_components as dbc

from cryocat.app import ids
import cryocat.app.datapool as _datapool
import cryocat.app.provenance as _prov
from cryocat.app.components.tablesave import get_csv_save_modal, register_csv_save_callbacks


# ── Results in the data pool ───────────────────────────────────────────────────

def adopt_result(
    df: pd.DataFrame,
    recorded: Any,
    *,
    label: str,
    entry_label: str,
    reader: str,
    dp_registry: dict | None,
    dp_next_id: Any,
    entry_kind: str | None = None,
    replaces: str | None = None,
) -> tuple[dict, dict, dict]:
    """Put the result table *df* into the data pool as one entry with all its rows.

    A rerun replaces its own result: when *replaces*, the entry of the same
    operation's previous result on the same object, is still in the pool, *df*
    replaces its payload and keeps its id; otherwise it becomes a new entry.
    The console binds *recorded*, the value the session script assigned, under
    the script's name for it, so the console and the script agree.

    Parameters
    ----------
    df:
        The result table.
    recorded:
        The value the recorded call returned (*df* itself, or what *df* was made from).
    label:
        Heading of the results table.
    entry_label:
        Label of the data-pool entry.
    reader:
        Reader key of the data-pool entry (the page that made it).
    dp_registry, dp_next_id:
        The data-pool stores.
    entry_kind:
        Per-kind id prefix of the entry (see :func:`cryocat.app.datapool.insert_entry`).
    replaces:
        Data-pool id of the previous result of the same operation on the same object.

    Returns
    -------
    tuple
        The data-pool registry, its next-id payload, and the slot dict
        ``{"data_id": ..., "label": ...}`` for ``{prefix}-obj-results``.
    """
    state = _datapool.DataPoolState.from_stores(dp_registry, dp_next_id)
    if replaces and replaces in state.registry:
        state, data_id = _datapool.replace_entry(state, replaces, df), replaces
    else:
        state, data_id = _datapool.insert_entry(
            state, df, label=entry_label, reader=reader, source_path="", entry_kind=entry_kind,
        )
    name = _prov.var_for_obj(recorded)
    if name:
        from cryocat.app.console.vars import register_console_var
        register_console_var(name, recorded)
    registry, next_id = state.to_stores()
    return registry, next_id, {"data_id": data_id, "label": label}


def slot_df(slot_data: dict | None) -> pd.DataFrame | None:
    """The full result table a slot refers to, or None when there is none (or its entry was removed)."""
    if not slot_data or not slot_data.get("data_id"):
        return None
    payload = _datapool._payloads.get(slot_data["data_id"])
    return None if payload is None else _datapool.as_table(payload)


# ── Layout ─────────────────────────────────────────────────────────────────────

def get_results_slot(prefix: str) -> html.Div:
    """Slot layout: static table + Save CSV (the table save dialog) + Send to editor.

    The page callback writes ``{object_id: slot_dict}`` to
    ``f"{prefix}-obj-results"``, with the slot dicts :func:`adopt_result`
    returns.  This module projects the active object's entry to
    ``f"{prefix}-slot-data"`` which drives display and TTM gating.

    Parameters
    ----------
    prefix:
        ID prefix for all elements in this component.
    """
    return html.Div([
        dcc.Store(id=f"{prefix}-obj-results", data={}),
        dcc.Store(id=f"{prefix}-slot-data"),
        get_csv_save_modal(f"{prefix}-slot"),
        html.Div(id=f"{prefix}-slot-display"),
        html.Div(
            [
                dbc.Button(
                    "Save CSV",
                    id=f"{prefix}-slot-save-csv-btn",
                    size="sm",
                    color="secondary",
                    className="me-1",
                ),
                dbc.Input(
                    id=f"{prefix}-slot-label",
                    placeholder="variable name",
                    size="sm",
                    style={"width": "120px", "display": "inline-block"},
                    className="me-1",
                ),
                dbc.Button(
                    "Send to editor",
                    id=f"{prefix}-slot-send-btn",
                    size="sm",
                    color="primary",
                    className="me-1",
                ),
                html.Span(
                    id=f"{prefix}-slot-status",
                    style={"fontSize": "0.78rem", "color": "#555"},
                ),
            ],
            style={"display": "flex", "alignItems": "center", "flexWrap": "wrap",
                   "gap": "2px", "marginTop": "6px"},
        ),
    ])


# ── Rendering helper ───────────────────────────────────────────────────────────

def _render_display(slot_data: dict | None) -> list:
    df = slot_df(slot_data)
    if df is None or df.empty:
        return [html.Small("No results yet.", style={"color": "#888"})]

    label: str = slot_data.get("label", "Results")
    cols = list(df.columns)
    records = df.to_dict("records")

    header_cells = [
        html.Th(c, style={"padding": "2px 8px", "fontWeight": "bold",
                           "borderBottom": "1px solid #dee2e6", "whiteSpace": "nowrap"})
        for c in cols
    ]
    body_rows = [
        html.Tr([
            html.Td(
                str(r.get(c, "")),
                style={"padding": "2px 8px", "fontSize": "0.8rem", "whiteSpace": "nowrap"},
            )
            for c in cols
        ])
        for r in records
    ]

    table = html.Div(
        html.Table(
            [html.Thead(html.Tr(header_cells)), html.Tbody(body_rows)],
            style={"borderCollapse": "collapse", "width": "100%"},
        ),
        style={
            "maxHeight": "340px",
            "overflowY": "auto",
            "overflowX": "auto",
            "border": "1px solid #dee2e6",
            "borderRadius": "4px",
            "padding": "4px",
        },
    )

    header_div = html.Div(
        f"{label} — {len(df)} rows",
        style={"fontWeight": "600", "fontSize": "0.85rem", "marginBottom": "4px"},
    )
    return [header_div, table]


# ── Callbacks ──────────────────────────────────────────────────────────────────

def register_results_slot_callbacks(
    app,
    prefix: str,
    active_id_store_id: str,
) -> None:
    """Register display, CSV-save, and send-to-editor callbacks for *prefix*.

    Parameters
    ----------
    active_id_store_id:
        ID of the dcc.Store that holds the currently-active object id (e.g.
        ``"surfaces-results-owner"`` or ``_CPX_SEL``).  Switching the active object
        immediately updates the display to that object's result.
    """

    @app.callback(
        Output(f"{prefix}-slot-data", "data"),
        Input(f"{prefix}-obj-results", "data"),
        Input(active_id_store_id, "data"),
    )
    def _project_active(obj_results, active_id):
        if not active_id or not obj_results:
            return None
        return (obj_results or {}).get(active_id)

    @app.callback(
        Output(f"{prefix}-slot-display", "children"),
        Input(f"{prefix}-slot-data", "data"),
    )
    def _update_display(slot_data):
        return _render_display(slot_data)

    def _slot_table(slot_data):
        df = slot_df(slot_data)
        return None if df is None or df.empty else df

    register_csv_save_callbacks(
        app, f"{prefix}-slot", table_states=[State(f"{prefix}-slot-data", "data")], table_fn=_slot_table,
    )

    @app.callback(
        Output(ids.DATA_POOL_REGISTRY, "data", allow_duplicate=True),
        Output(ids.DATA_POOL_NEXT_ID, "data", allow_duplicate=True),
        Output(f"{prefix}-slot-status", "children"),
        Input(f"{prefix}-slot-send-btn", "n_clicks"),
        State(f"{prefix}-slot-data", "data"),
        State(f"{prefix}-slot-label", "value"),
        State(ids.DATA_POOL_REGISTRY, "data"),
        State(ids.DATA_POOL_NEXT_ID, "data"),
        prevent_initial_call=True,
    )
    def _send_to_editor(_, slot_data, label_val, dp_registry, dp_next_id):
        df = slot_df(slot_data)
        if df is None or df.empty:
            return no_update, no_update, "No results to send."
        # A copy under the typed label, as the NN and TANGO pages copy their
        # results: editing it never changes the result itself.
        state = _datapool.DataPoolState.from_stores(dp_registry, dp_next_id)
        entry_label = (
            (label_val or "").strip()
            or state.registry.get(slot_data["data_id"], {}).get("label")
            or slot_data.get("label", "results")
        )
        state, entry_id = _datapool.insert_entry(
            state, df.copy(),
            label=entry_label,
            reader="dataframe",
            source_path="",
        )
        new_reg, new_next = state.to_stores()
        return new_reg, new_next, f"Sent '{entry_label}' → {entry_id}."
