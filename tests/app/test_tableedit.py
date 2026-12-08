"""Tests for cryocat.app.components.tableedit.

Covers Select inverse: the selection store gets every filtered row not
selected, and the grid's ``selectedRows`` gets the same rows, so its
checkboxes follow.
"""
from __future__ import annotations

import pytest

_IDS = [1.0, 2.0, 3.0, 4.0, 5.0]


def _pool_table():
    """A pool motl with five rows; return its ref ``{"motl_id": …}``."""
    from cryocat.core.cryomotl import Motl
    from cryocat.app.pool import PoolState, insert_motl

    df = Motl.create_empty_motl_df()
    for i, sid in enumerate(_IDS):
        df.loc[i] = 0.0
        df.loc[i, "subtomo_id"] = sid
        df.loc[i, "x"] = float(i)
    _, mid = insert_motl(PoolState.from_stores({}, {}, 0), df)
    return {"motl_id": mid}


def _select_inverse(app, prefix: str):
    for entry in app.callback_map.values():
        fn = getattr(entry.get("callback"), "__wrapped__", None)
        if fn is not None and fn.__name__ == "select_inverse_rows" and prefix in str(entry):
            return fn
    raise LookupError("select_inverse_rows not registered")


def test_select_inverse_updates_store_and_grid_selected_rows():
    import dash
    from cryocat.app.components.tableedit import register_tableedit_callbacks

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    register_tableedit_callbacks(app, "te")
    ref = _pool_table()
    ids, rows = _select_inverse(app, "te")(1, ref, {}, {}, [1.0, 4.0])
    assert ids == [2.0, 3.0, 5.0]
    assert rows == [
        {"__rowid__": 1, "subtomo_id": 2.0},
        {"__rowid__": 2, "subtomo_id": 3.0},
        {"__rowid__": 4, "subtomo_id": 5.0},
    ]


def test_select_inverse_writes_grid_selected_rows():
    import dash
    from cryocat.app.components.tableedit import register_tableedit_callbacks

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    register_tableedit_callbacks(app, "te")
    cb = next(c for c in app._callback_list if any(i["id"] == "te-select-inverse-btn" for i in c["inputs"]))
    assert "te-selection-ids-store.data" in cb["output"]
    assert "te-grid.selectedRows" in cb["output"]


@pytest.mark.slow
def test_select_inverse_checks_the_grid_rows_in_browser(dash_duo):
    """In the browser the inverted rows show as selected in the infinite grid."""
    import dash
    from dash import Input, Output, dcc, html
    from dash.testing.wait import until
    from cryocat.app.suite.app import POOL_STORES
    from cryocat.app.components.graphsettings import get_graph_settings_components
    from cryocat.app.components.tableview import get_table_component, register_table_callbacks
    from cryocat.app.pool import resolve_df, resolve_n_rows

    ref = _pool_table()
    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    app.layout = html.Div([
        *POOL_STORES,
        *get_graph_settings_components(),
        dcc.Store(id="te-global-data-store"),
        html.Button("load", id="te-load-btn"),
        get_table_component("te"),
    ])
    register_table_callbacks(app, "te", resolve_df=resolve_df, resolve_n_rows=resolve_n_rows)

    @app.callback(
        Output("te-global-data-store", "data", allow_duplicate=True),
        Input("te-load-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def _load(_):
        return ref

    dash_duo.start_server(app)
    dash_duo.wait_for_element("#te-load-btn")
    dash_duo.find_element("#te-load-btn").click()
    until(lambda: len(dash_duo.find_elements("#te-grid .ag-row")) == len(_IDS), 15, msg="grid rows did not load")

    def _selected() -> list[str]:
        return dash_duo.driver.execute_script(
            "var api = dash_ag_grid.getApi('te-grid');"
            "return api ? api.getSelectedNodes().map(function(n) { return n.id; }).sort() : [];"
        )

    dash_duo.driver.execute_script("document.getElementById('te-select-inverse-btn').click()")
    until(lambda: _selected() == ["0", "1", "2", "3", "4"], 15, msg=f"inverse of nothing not shown: {_selected()}")
