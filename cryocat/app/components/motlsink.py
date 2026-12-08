"""'Send to editor' output — hands a tool-produced motl into the suite pool.

A tool drops ``get_send_to_editor_button(prefix)`` into its layout and calls
``register_send_to_editor_callbacks(app, prefix, result_store_id)`` in its
``register_callbacks``.  When it produces a motl through a recorded call, it
writes :func:`offer_motl`'s handle to ``result_store_id``; the motl itself stays
on the server.  On click, the offered motl is appended to the suite-global pool
(see :mod:`cryocat.app.ids` and :mod:`cryocat.app.pool`) as a new active entry,
recorded as ``motl_N = cryomotl.Motl(motl_df=<name>.df)``.  The editor surfaces
it as a new tab via the same pool-driven tab creation as a fresh load.

Used by tools that emit motls (STA, NN, future structure). Pana does *not* use
this — it produces CSVs, not motls.
"""

from dash import html, Input, Output, State, no_update
import dash_bootstrap_components as dbc

from cryocat.app import ids
from cryocat.app.pool import PoolState


# Motls offered to the editor, by their name in the session script.
_offered: dict[str, object] = {}


def offer_motl(motl) -> dict:
    """Hold *motl* for a Send-to-editor button; return the handle for its result store.

    *motl* is the result of a recorded call, so it has a name in the session
    script; the send refers to it by that name.
    """
    from cryocat.app.logger import script_name

    name = script_name(motl)
    if name is None:
        raise ValueError("Only a motl with a name in the session script can be sent to the editor.")
    _offered[name] = motl
    return {"name": name, "n_rows": len(motl.df)}


def clear_offered() -> None:
    """Drop every offered motl (new session, tests)."""
    _offered.clear()


def get_send_to_editor_button(prefix):
    """A label input + 'Send to editor' button for handing a motl to the pool.

    Ids:
      * ``f"{prefix}-send-label"``     -- optional text label for the new entry
      * ``f"{prefix}-send-to-editor"`` -- the action button
      * ``f"{prefix}-send-status"``    -- status text
    """
    return html.Div(
        [
            dbc.Input(
                id=f"{prefix}-send-label",
                type="text",
                placeholder="Label for the new motl (optional)",
                size="sm",
                style={"marginBottom": "0.4rem"},
            ),
            dbc.Button(
                "Send to editor",
                id=f"{prefix}-send-to-editor",
                color="primary",
                size="sm",
                style={"width": "100%"},
            ),
            html.Div(
                id=f"{prefix}-send-status",
                style={"color": "var(--color9)", "marginTop": "0.4rem"},
            ),
        ],
        id=f"{prefix}-motl-sink",
    )


def register_send_to_editor_callbacks(app, prefix, result_store_id):
    """Wire the 'Send to editor' button to the suite pool.

    On click: take the motl :func:`offer_motl` holds for the handle in
    ``result_store_id`` and add a copy of it to the pool through
    :func:`~cryocat.app.apputils.run_operation_to_pool`, so the session record
    gains the new ``motl_N``.  The editor picks it up reactively as a new tab.

    Parameters
    ----------
    app : dash.Dash
        The Dash app.
    prefix : str
        The id prefix used in :func:`get_send_to_editor_button`.
    result_store_id : str
        Id of the tool's store holding the :func:`offer_motl` handle.
    """

    @app.callback(
        Output(ids.POOL_REGISTRY, "data", allow_duplicate=True),
        Output(ids.POOL_META, "data", allow_duplicate=True),
        Output(ids.POOL_NEXT_ID, "data", allow_duplicate=True),
        Output(f"{prefix}-send-status", "children"),
        Input(f"{prefix}-send-to-editor", "n_clicks"),
        State(result_store_id, "data"),
        State(f"{prefix}-send-label", "value"),
        State(ids.POOL_REGISTRY, "data"),
        State(ids.POOL_META, "data"),
        State(ids.POOL_NEXT_ID, "data"),
        prevent_initial_call=True,
    )
    def _send(n_clicks, handle, label, registry, pool_meta, next_id):
        if not n_clicks:
            return no_update, no_update, no_update, no_update
        name = (handle or {}).get("name")
        motl = _offered.get(name)
        if motl is None:
            return no_update, no_update, no_update, "No result motl to send."

        from cryocat.core.cryomotl import Motl
        from cryocat.app import provenance as _prov
        from cryocat.app.apputils import run_operation_to_pool

        _prov.register_intermediate(motl.df, f"{name}.df")
        state = PoolState.from_stores(registry, pool_meta, next_id)
        try:
            state, motl_id, _ = run_operation_to_pool(Motl, {"motl_df": motl.df}, state, label=label or None)
        except Exception as exc:
            return no_update, no_update, no_update, f"Send failed: {exc}"
        display_label = state.registry[motl_id]["label"]
        return (*state.to_stores(), f"Sent '{display_label}' to the editor.")
