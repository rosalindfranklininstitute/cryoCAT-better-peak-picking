"""Tests for the data pool page (cryocat/app/suite/pages/pdatapool.py).

Covers the per-slot table views: the columnDefs and the row block each slot
grid receives for a data-pool entry shown in a slot (a DataFrame and a 2-D
array), plus a browser check that the grid cells show text.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.app.assertions import assert_grid_cells_have_text, assert_grid_shows

_CSV = Path(__file__).resolve().parents[1] / "test_data" / "nnana_data" / "nn_stats_radius_tomo_id_0.1.csv"
_ROWS_REQUEST = {"startRow": 0, "endRow": 1000, "sortModel": [], "filterModel": {}}
_N_SLOTS = 5


# ── Helpers ─────────────────────────────────────────────────────────────────


def _page_app():
    import dash
    from cryocat.app.suite.pages import pdatapool

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    pdatapool.register_callbacks(app)
    return app


def _callback(app, name: str, output: str):
    """Return the undecorated callback *name* whose output key contains *output*."""
    for key, entry in app.callback_map.items():
        fn = getattr(entry.get("callback"), "__wrapped__", None)
        if fn is not None and fn.__name__ == name and output in key:
            return fn
    raise LookupError(f"no callback {name!r} writing {output!r}")


def _call(fn, *args, triggered: str = ""):
    """Run *fn* inside a Dash callback context (for ``ctx.triggered_id``)."""
    from contextvars import copy_context
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    def _run():
        context_value.set(AttributeDict(triggered_inputs=[{"prop_id": triggered, "value": None}]))
        return fn(*args)

    return copy_context().run(_run)


def _grid_payload(app, prefix: str, ref: dict) -> tuple[list[dict], list[dict]]:
    """columnDefs and first-block rowData that ``{prefix}-grid`` receives for *ref*, JSON round-tripped."""
    import json
    from dash._utils import to_json

    cols = _call(
        _callback(app, "_cols", f"{prefix}-grid.columnDefs"), ref, {}, None,
        triggered=f"{prefix}-global-data-store.data",
    )
    resp, _ = _call(
        _callback(app, "_rows", f"{prefix}-grid.getRowsResponse"), _ROWS_REQUEST, ref, {},
        triggered=f"{prefix}-rows-request-store.data",
    )
    assert isinstance(resp, dict), f"_rows returned {resp!r} instead of a getRowsResponse"
    wire = json.loads(to_json({"columnDefs": cols[0], "rowData": resp["rowData"]}))
    return wire["columnDefs"], wire["rowData"]


def _slot0_ref(app, payload) -> dict:
    """Insert *payload* into the data pool, show it in slot 1; return the slot table ref."""
    from cryocat.app import datapool

    state, data_id = datapool.insert_entry(
        datapool.DataPoolState.from_stores({}, 0), payload, label="small", reader="test", source_path="",
    )
    registry, _ = state.to_stores()
    slot_map = [data_id] + [None] * (_N_SLOTS - 1)
    refs = _callback(app, "_sync_pool_to_dp_slots", "dp-view-0-tabv-global-data-store.data")(
        slot_map, {}, registry, *[None] * _N_SLOTS,
    )
    assert refs[0] is not None, f"slot 1 got no table ref for a {registry[data_id].get('kind')!r} entry"
    return refs[0]


# ── Non-browser: the data the slot grid receives ──────────────────────────────


class TestDataPoolTableContent:
    """The callbacks feeding a data-pool slot grid give rows for every column."""

    def test_dataframe_entry_grid_rows_carry_every_column(self):
        df = pd.read_csv(_CSV)
        app = _page_app()
        ref = _slot0_ref(app, df)
        col_defs, rows = _grid_payload(app, "dp-view-0-tabv", ref)
        assert_grid_shows(col_defs, rows, df)

    def test_array_entry_grid_rows_carry_every_column(self):
        arr = np.arange(12, dtype=float).reshape(4, 3) + 0.5
        app = _page_app()
        ref = _slot0_ref(app, arr)
        col_defs, rows = _grid_payload(app, "dp-view-0-tabv", ref)
        assert_grid_shows(col_defs, rows, pd.DataFrame(arr, columns=["col_0", "col_1", "col_2"]))


# ── Browser: the slot grid's cells contain text ──────────────────────────────


@pytest.mark.slow
def test_dataframe_entry_grid_cells_show_text_in_browser(dash_duo):
    import dash
    from dash import Input, Output, html
    from cryocat.app.suite.app import POOL_STORES
    from cryocat.app.components.graphsettings import get_graph_settings_components
    from cryocat.app.suite.pages import pdatapool

    ref = _slot0_ref(_page_app(), pd.read_csv(_CSV))

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    app.layout = html.Div(
        [
            html.Button("Load", id="grid-test-load-btn"),
            *POOL_STORES,
            *get_graph_settings_components(),
            pdatapool.layout,
        ]
    )
    pdatapool.register_callbacks(app)

    @app.callback(
        Output("dp-view-0-tabv-global-data-store", "data", allow_duplicate=True),
        Output("dp-tab-0", "disabled", allow_duplicate=True),
        Output("dp-tabs", "active_tab", allow_duplicate=True),
        Input("grid-test-load-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def _load(_):
        return ref, False, "dp-slot-0"

    dash_duo.start_server(app)
    dash_duo.wait_for_element("#grid-test-load-btn")
    dash_duo.driver.execute_script("document.getElementById('grid-test-load-btn').click()")
    assert_grid_cells_have_text(dash_duo, "dp-view-0-tabv-grid")


@pytest.mark.slow
def test_pdatapool_page_loads_in_browser(dash_duo, suite_app, monkeypatch):
    """The Tables page loads, its main components render, and the console shows no errors."""
    from cryocat.app.suite.pages import pdatapool
    from tests.app.conftest import main_component_ids, open_suite_page

    errors = open_suite_page(dash_duo, suite_app, "datapool", monkeypatch)
    missing = [cid for cid in main_component_ids(pdatapool.layout) if not dash_duo.find_elements(cid, attribute="ID")]
    assert not missing, f"components not rendered: {missing}"
    assert not errors, f"browser errors: {errors}"


# ── Workflow: a loaded table's column written into a motl ─────────────────────


@pytest.mark.slow
def test_table_column_copied_from_another_table_in_browser(dash_duo, suite_app, monkeypatch, tmp_path):
    """Copy a column from one table into another on the Tables page, matched by a column of each.

    Both tables are loaded with the Utilities page's file loader into the data pool.  The
    destination's ``pid`` is matched against the source's ``key``; a row with no match gets
    the value typed for unmatched rows.  The copy is applied to the working copy, then to
    the original entry.
    """
    import numpy as np
    import pandas as pd
    from cryocat.app import datapool, ids
    from tests.app.conftest import choose, click, component_props, element_text, navigate, open_suite_page, set_props, wait_for

    n = 50
    dest = pd.DataFrame({"pid": np.arange(1, n + 1), "copied": np.zeros(n)})
    source = pd.DataFrame({"key": np.arange(n, 1, -1), "value": np.arange(n, 1, -1) * 10.0})  # no row for pid 1
    dest_path, source_path = tmp_path / "dest.csv", tmp_path / "source.csv"
    dest.to_csv(dest_path, index=False)
    source.to_csv(source_path, index=False)

    open_suite_page(dash_duo, suite_app, "utilities", monkeypatch)

    def entries():
        return set(component_props(dash_duo, ids.DATA_POOL_REGISTRY).get("data") or {})

    def load(path):
        before = entries()
        set_props(dash_duo, {"type": "path-input", "owner": "util-load-path"}, value=str(path))
        choose(dash_duo, "util-load-reader-dd", "ioutils.df_load")
        click(dash_duo, "util-load-btn")
        (data_id,) = wait_for(lambda: entries() - before,
                              message=f"the table never loaded: {element_text(dash_duo, 'util-load-status')!r}")
        return data_id

    dest_id, source_id = load(dest_path), load(source_path)

    navigate(dash_duo, "datapool")
    choose(dash_duo, "dp-edit-src-dd", f"data:{dest_id}")
    choose(dash_duo, "dp-edit-op-dd", "assign_column")
    choose(dash_duo, "dp-edit-assign-from-dd", f"data:{source_id}")
    choose(dash_duo, "dp-edit-assign-match-src-dd", "key")
    choose(dash_duo, "dp-edit-assign-match-dst-dd", "pid")
    choose(dash_duo, {"type": "dp-edit-assign-val-col", "index": 0}, "value")
    choose(dash_duo, {"type": "dp-edit-assign-dst-col", "index": 0}, "copied")
    set_props(dash_duo, "dp-edit-assign-fill", value="-1")
    click(dash_duo, "dp-edit-apply-btn")
    wait_for(lambda: "Copied 1 column" in element_text(dash_duo, "dp-edit-status"),
             message=f"the copy was not applied: {element_text(dash_duo, 'dp-edit-status')!r}")
    click(dash_duo, "dp-wc-apply-btn")
    expected = dest["pid"].map(source.set_index("key")["value"]).fillna(-1.0)
    (written,) = wait_for(
        lambda: (lambda df: (df,) if np.allclose(df["copied"], expected) else None)(datapool.get_payload(dest_id)),
        message=f"the original was not updated: {element_text(dash_duo, 'dp-wc-commit-status')!r}",
    )
    assert len(written) == n
    assert written.loc[written["pid"] == 1, "copied"].item() == -1.0
