"""Tests for the NN analysis page (cryocat/app/suite/pages/pnn.py).

Covers the NN result tables in the slot tabs: the columnDefs and the row
block each slot grid receives from its callbacks, for a computed, a
post-processed and a loaded NN table, plus a browser check that the grid
cells show text.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.app.assertions import assert_grid_cells_have_text, assert_grid_shows

_NN_MOTL = Path(__file__).resolve().parents[1] / "test_data" / "nn_test_motl.em"
_ROWS_REQUEST = {"startRow": 0, "endRow": 1000, "sortModel": [], "filterModel": {}}
_NN_SLOTS = 5


# ── Helpers ─────────────────────────────────────────────────────────────────


def _page_app():
    import dash
    from cryocat.app.suite.pages import pnn

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    pnn.register_callbacks(app)
    return app


def _callback(app, name: str, output: str):
    """Return the undecorated callback *name* whose output key contains *output*."""
    for key, entry in app.callback_map.items():
        fn = getattr(entry.get("callback"), "__wrapped__", None)
        if fn is not None and fn.__name__ == name and output in key:
            return fn
    raise LookupError(f"no callback {name!r} writing {output!r}")


def _call(fn, *args, triggered: str = "", states_list: list | None = None):
    """Run *fn* inside a Dash callback context (for ``ctx.triggered_id`` / ``ctx.states_list``)."""
    from contextvars import copy_context
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    def _run():
        context_value.set(
            AttributeDict(
                triggered_inputs=[{"prop_id": triggered, "value": None}],
                states_list=states_list or [],
            )
        )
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


def _pool_motl():
    """Put the small NN test motl into the motl pool; return (PoolState, motl_id)."""
    from cryocat.core.cryomotl import Motl
    from cryocat.app import pool

    motl = Motl.load(str(_NN_MOTL))
    return pool.insert_motl(pool.PoolState({}, {}, 0), motl.df, label="nn test")


def _compute(app, *, angular_on: bool = False) -> tuple:
    """Run the page's Compute NN callback with default form values; return its outputs."""
    import dash

    state, motl_id = _pool_motl()
    out = _callback(app, "compute_nn", "nn-stats-text.children")(
        1, [motl_id], [], [], angular_on, False, {}, 0, {},
        state.registry, state.meta, state.next_id, [None] * _NN_SLOTS,
    )
    assert out[4] is not dash.no_update, f"NN analysis not computed: {out[0]}"
    return state, out


def _slot0_ref(app, slot_map: list) -> dict:
    refs = _callback(app, "_sync_nn_slot_stores", "nn-slot-0-tabv-global-data-store.data")(
        slot_map, *[None] * _NN_SLOTS,
    )
    return refs[0]


# ── Non-browser: the data the slot grid receives ──────────────────────────────


class TestNnTableContent:
    """The callbacks feeding the NN slot grid give rows for every column."""

    def test_computed_nn_grid_rows_carry_every_column(self):
        from cryocat.app import datapool

        app = _page_app()
        _, out = _compute(app)
        ref = _slot0_ref(app, out[4])
        col_defs, rows = _grid_payload(app, "nn-slot-0-tabv", ref)
        assert_grid_shows(col_defs, rows, datapool.resolve_df(ref))

    def test_computed_nn_with_angular_distances_grid_rows_carry_every_column(self):
        from cryocat.app import datapool

        app = _page_app()
        _, out = _compute(app, angular_on=True)
        assert "Angular distance" in out[0], f"angular distances not added: {out[0]}"
        ref = _slot0_ref(app, out[4])
        col_defs, rows = _grid_payload(app, "nn-slot-0-tabv", ref)
        assert_grid_shows(col_defs, rows, datapool.resolve_df(ref))

    def test_postprocessed_nn_grid_rows_carry_every_column(self):
        import dash
        from cryocat.app import datapool

        app = _page_app()
        state, out = _compute(app)
        data_id = out[4][0]
        pp = _callback(app, "_apply_postprocessing", "nn-pp-status.children")(
            1, ["score", "class"], ["qp", "nn"], False, [], [], True,
            state.registry, state.meta, state.next_id, data_id, "nn-slot-0",
        )
        ref = pp[0]
        assert ref is not dash.no_update, f"post-processing did not update slot 1: {pp[_NN_SLOTS]}"
        assert "failed" not in pp[_NN_SLOTS], pp[_NN_SLOTS]
        col_defs, rows = _grid_payload(app, "nn-slot-0-tabv", ref)
        assert_grid_shows(col_defs, rows, datapool.resolve_df(ref))

    def test_postprocessing_changes_the_copy_not_the_original(self):
        import pandas as pd
        from cryocat.app import datapool

        app = _page_app()
        state, out = _compute(app)
        data_id = out[4][0]
        original = datapool.get_payload(data_id).copy()
        pp = _callback(app, "_apply_postprocessing", "nn-pp-status.children")(
            1, ["score", "class"], ["qp", "nn"], False, [], [], True,
            state.registry, state.meta, state.next_id, data_id, "nn-slot-0",
        )
        copy_ref = pp[0]
        assert "data_id" not in copy_ref
        assert "copy" in copy_ref["label"]
        assert set(datapool.resolve_df(copy_ref).columns) > set(original.columns)
        pd.testing.assert_frame_equal(datapool.get_payload(data_id), original)

    def test_loaded_nn_grid_rows_carry_every_column(self, tmp_path):
        import dash
        from cryocat.analysis.nnana import NearestNeighbors
        from cryocat.core.cryomotl import Motl
        from cryocat.app import datapool

        csv_path = tmp_path / "nn.csv"
        NearestNeighbors(Motl.load(str(_NN_MOTL))).write_out(str(csv_path))

        app = _page_app()
        status, loaded = _call(
            _callback(app, "_load", "nn-src-ts-loaded.data"), 1, str(csv_path), [None],
            triggered="nn-src-ts-load-btn.n_clicks",
            states_list=[{}, [{"id": {"type": "nn-src-ts-extra", "param": "motl_selection"}}]],
        )
        assert loaded is not dash.no_update, f"NN table not loaded: {status}"
        out = _callback(app, "_handle_nn_loaded", "nn-used-motls-store.data")(loaded, None, {}, {}, 0, [None] * _NN_SLOTS)
        slot_map = out[-2]
        assert slot_map is not dash.no_update, "loaded NN table was not given a slot"
        ref = _slot0_ref(app, slot_map)
        col_defs, rows = _grid_payload(app, "nn-slot-0-tabv", ref)
        assert_grid_shows(col_defs, rows, datapool.resolve_df(ref))


# ── Loading an NN table from a CSV file ─────────────────────────────────────

_NN_DATA = Path(__file__).resolve().parents[1] / "test_data" / "nnana_data"


def _load_nn_csv(app, path: Path):
    """Run the NN page's file load and loaded-table handler; return (status, slot_map)."""
    import dash

    status, loaded = _call(
        _callback(app, "_load", "nn-src-ts-loaded.data"), 1, str(path), [None],
        triggered="nn-src-ts-load-btn.n_clicks",
        states_list=[{}, [{"id": {"type": "nn-src-ts-extra", "param": "motl_selection"}}]],
    )
    if loaded is dash.no_update:
        return status, None
    out = _callback(app, "_handle_nn_loaded", "nn-used-motls-store.data")(loaded, None, {}, {}, 0, [None] * _NN_SLOTS)
    return status, out[-2]


@pytest.mark.parametrize("name", sorted(p.name for p in _NN_DATA.glob("nn_stats_radius_*.csv")))
def test_nn_tables_in_test_data_load(name):
    status, slot_map = _load_nn_csv(_page_app(), _NN_DATA / name)
    assert slot_map is not None and slot_map[0], f"{name} did not load: {status}"


def test_nn_table_loads_whatever_the_column_order_and_extra_columns(tmp_path):
    import pandas as pd
    from cryocat.analysis.nnana import NearestNeighbors
    from cryocat.core.cryomotl import Motl

    written = tmp_path / "nn.csv"
    NearestNeighbors(Motl.load(str(_NN_MOTL))).write_out(str(written))
    df = pd.read_csv(written)
    df["source_motl"] = "motl_1"
    shuffled = tmp_path / "nn_shuffled.csv"
    df[list(reversed(df.columns))].to_csv(shuffled, index=False)

    status, slot_map = _load_nn_csv(_page_app(), shuffled)
    assert slot_map is not None and slot_map[0], f"shuffled NN table did not load: {status}"


def test_nn_table_without_pair_ids_is_refused(tmp_path):
    import pandas as pd

    path = tmp_path / "no_ids.csv"
    pd.DataFrame({"qp_subtomo_id": [1, 2], "nn_dist": [1.0, 2.0]}).to_csv(path, index=False)
    status, slot_map = _load_nn_csv(_page_app(), path)
    assert slot_map is None
    assert "nn_subtomo_id" in status


# ── Browser: the slot grid's cells contain text ──────────────────────────────


@pytest.mark.slow
def test_nn_grid_cells_show_text_in_browser(dash_duo):
    import dash
    from dash import Input, Output, html
    from cryocat.app.suite.app import POOL_STORES
    from cryocat.app.components.graphsettings import get_graph_settings_components
    from cryocat.app.suite.pages import pnn

    page_app = _page_app()
    _, out = _compute(page_app)
    ref = _slot0_ref(page_app, out[4])

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    app.layout = html.Div(
        [
            html.Button("Load", id="grid-test-load-btn"),
            *POOL_STORES,
            *get_graph_settings_components(),
            pnn.layout,
        ]
    )
    pnn.register_callbacks(app)

    @app.callback(
        Output("nn-slot-0-tabv-global-data-store", "data", allow_duplicate=True),
        Output("nn-slot-tab-0", "disabled", allow_duplicate=True),
        Output("nn-slot-tabs", "active_tab", allow_duplicate=True),
        Input("grid-test-load-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def _load(_):
        return ref, False, "nn-slot-0"

    dash_duo.start_server(app)
    dash_duo.wait_for_element("#grid-test-load-btn")
    dash_duo.driver.execute_script("document.getElementById('grid-test-load-btn').click()")
    assert_grid_cells_have_text(dash_duo, "nn-slot-0-tabv-grid")


@pytest.mark.slow
def test_pnn_page_loads_in_browser(dash_duo, suite_app, monkeypatch):
    """The Nearest Neighbor page loads, its main components render, and the console shows no errors."""
    from cryocat.app.suite.pages import pnn
    from tests.app.conftest import main_component_ids, open_suite_page

    errors = open_suite_page(dash_duo, suite_app, "nn", monkeypatch)
    missing = [cid for cid in main_component_ids(pnn.layout) if not dash_duo.find_elements(cid, attribute="ID")]
    assert not missing, f"components not rendered: {missing}"
    assert not errors, f"browser errors: {errors}"


# ── Workflow: compute NN, check the table, change the copy ────────────────────


@pytest.mark.slow
def test_nn_compute_shows_the_table_and_the_copy_changes_alone_in_browser(dash_duo, suite_app, monkeypatch):
    """Compute nearest neighbors of a small motl; the slot shows the table-pool copy, labelled "(copy)".

    Removing rows from the copy leaves the original data-pool entry as it was, and the
    slot's table shows the copy's rows with text in their cells.
    """
    from cryocat.app import datapool, ids, pool
    from tests.app.assertions import assert_grid_cells_have_text
    from tests.app.conftest import (
        SUITE_GRID_TIMEOUT, click, component_props, element_text, grid_rows, navigate, open_suite_page, set_props,
        wait_for,
    )

    open_suite_page(dash_duo, suite_app, "editor", monkeypatch)
    motls_before = set(pool._payloads)
    set_props(dash_duo, {"type": "path-input", "owner": "me-load-motl-path"}, value=str(_NN_MOTL))
    click(dash_duo, "me-load-motl-load-btn")
    (motl_id,) = wait_for(lambda: set(pool._payloads) - motls_before - {"dp-view"}, message="the motl never loaded")

    navigate(dash_duo, "nn")
    wait_for(lambda: any((o or {}).get("value") == motl_id for o in component_props(dash_duo, "nn-pp-dropdown").get("options") or []),
             message="the pool picker never offered the motl")
    set_props(dash_duo, "nn-pp-dropdown", value=[motl_id])
    def entries():
        return set(component_props(dash_duo, ids.DATA_POOL_REGISTRY).get("data") or {})

    entries_before = entries()
    click(dash_duo, "nn-compute-btn")
    (nn_id,) = wait_for(lambda: entries() - entries_before,
                        message=f"no NN result: {element_text(dash_duo, 'nn-stats-text')!r}")

    ref = wait_for(lambda: component_props(dash_duo, "nn-slot-0-tabv-global-data-store").get("data"))
    assert ref["label"].endswith("(copy)"), ref
    original = datapool.get_payload(nn_id).copy()
    assert len(datapool.resolve_df(ref)) == len(original)

    grid = "nn-slot-0-tabv-grid"
    assert_grid_cells_have_text(dash_duo, grid, timeout=SUITE_GRID_TIMEOUT)

    # Change the copy: select three of its rows in the slot's grid and remove them.
    set_props(dash_duo, grid, selectedRows=wait_for(lambda: grid_rows(dash_duo, grid))[:3])
    wait_for(lambda: len(component_props(dash_duo, "nn-slot-0-tabv-selection-ids-store").get("data") or []) == 3,
             message="the selection was not taken up")
    click(dash_duo, "nn-slot-0-tabv-remove-rows-btn")
    try:
        wait_for(lambda: len(datapool.resolve_df(datapool.copy_of(nn_id))) == len(original) - 3)
    except AssertionError:
        raise AssertionError(
            "removing rows never changed the copy; selection store "
            f"{component_props(dash_duo, 'nn-slot-0-tabv-selection-ids-store').get('data')}, grid selectedRows "
            f"{str(component_props(dash_duo, grid).get('selectedRows'))[:300]}, remove button disabled "
            f"{component_props(dash_duo, 'nn-slot-0-tabv-remove-rows-btn').get('disabled')}, "
            f"copy rows {len(datapool.resolve_df(datapool.copy_of(nn_id)))}"
        )
    assert datapool.get_payload(nn_id).equals(original)
