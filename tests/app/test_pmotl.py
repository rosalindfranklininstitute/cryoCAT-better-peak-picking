"""Tests for the motl editor page (cryocat/app/suite/pages/pmotl.py).

Covers the per-slot motl tables: the columnDefs the slot grid is built with
and the rowData its callback pushes for a pool motl, plus a browser check
that the grid cells show text.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.app.assertions import assert_grid_cells_have_text, assert_grid_shows

_MOTL = Path(__file__).resolve().parents[1] / "test_data" / "au_1.em"
_N_SLOTS = 5


# ── Helpers ─────────────────────────────────────────────────────────────────


def _page_app():
    import dash
    from cryocat.app.suite.pages import pmotl

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    pmotl.register_callbacks(app)
    return app


def _callback(app, name: str, output: str):
    """Return the undecorated callback *name* whose output key contains *output*."""
    for key, entry in app.callback_map.items():
        fn = getattr(entry.get("callback"), "__wrapped__", None)
        if fn is not None and fn.__name__ == name and output in key:
            return fn
    raise LookupError(f"no callback {name!r} writing {output!r}")


def _find(node, component_id: str):
    """Depth-first search of a layout for the component with *component_id*."""
    if node is None or isinstance(node, (str, int, float, bool)):
        return None
    if isinstance(node, (list, tuple)):
        for child in node:
            found = _find(child, component_id)
            if found is not None:
                return found
        return None
    if getattr(node, "id", None) == component_id:
        return node
    return _find(getattr(node, "children", None), component_id)


def _slot0_ref(app) -> dict:
    """Load the small motl into the pool and sync it to slot 1; return the slot table ref."""
    from cryocat.core.cryomotl import Motl
    from cryocat.app import pool

    motl = Motl.load(str(_MOTL))
    state, motl_id = pool.insert_motl(pool.PoolState({}, {}, 0), motl.df, label="au_1")
    slot_map = [motl_id] + [None] * (_N_SLOTS - 1)
    out = _callback(app, "sync_pool_to_slots", "me-0-motl-data-store.data")(
        slot_map, state.meta, state.registry, *[None] * _N_SLOTS,
    )
    return out[-_N_SLOTS]


# ── Non-browser: the data the slot grid receives ──────────────────────────────


class TestMotlTableContent:
    """The slot grid's columnDefs and pushed rowData cover every motl column."""

    def test_motl_grid_rows_carry_every_column(self):
        import json
        from dash._utils import to_json
        from cryocat.app import pool
        from cryocat.app.suite.pages import pmotl

        app = _page_app()
        ref = _slot0_ref(app)
        row_data, _, _, _, _ = _callback(app, "_set_rows", "me-0-tabv-grid.rowData")(ref, None)
        grid = _find(pmotl.layout, "me-0-tabv-grid")
        assert grid is not None, "me-0-tabv-grid not in the pmotl layout"
        wire = json.loads(to_json({"columnDefs": grid.columnDefs, "rowData": row_data}))
        assert_grid_shows(wire["columnDefs"], wire["rowData"], pool.resolve_df(ref))


# ── Browser: the slot grid's cells contain text ──────────────────────────────


@pytest.mark.slow
def test_motl_grid_cells_show_text_in_browser(dash_duo):
    import dash
    from dash import Input, Output, html
    from cryocat.app.suite.app import POOL_STORES
    from cryocat.app.components.graphsettings import get_graph_settings_components
    from cryocat.app.suite.pages import pmotl

    ref = _slot0_ref(_page_app())

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    app.layout = html.Div(
        [
            html.Button("Load", id="grid-test-load-btn"),
            *POOL_STORES,
            *get_graph_settings_components(),
            pmotl.layout,
        ]
    )
    pmotl.register_callbacks(app)

    @app.callback(
        Output("me-0-tabv-global-data-store", "data", allow_duplicate=True),
        Output("me-tab-slot-0", "disabled", allow_duplicate=True),
        Output("me-tabs", "active_tab", allow_duplicate=True),
        Input("grid-test-load-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def _load(_):
        return ref, False, "me-tab-0"

    dash_duo.start_server(app)
    dash_duo.wait_for_element("#grid-test-load-btn")
    dash_duo.driver.execute_script("document.getElementById('grid-test-load-btn').click()")
    assert_grid_cells_have_text(dash_duo, "me-0-tabv-grid")


@pytest.mark.slow
def test_pmotl_page_loads_in_browser(dash_duo, suite_app, monkeypatch):
    """The Motl Editor page loads, its main components render, and the console shows no errors."""
    from cryocat.app.suite.pages import pmotl
    from tests.app.conftest import main_component_ids, open_suite_page

    errors = open_suite_page(dash_duo, suite_app, "editor", monkeypatch)
    missing = [cid for cid in main_component_ids(pmotl.layout) if not dash_duo.find_elements(cid, attribute="ID")]
    assert not missing, f"components not rendered: {missing}"
    assert not errors, f"browser errors: {errors}"


# ── Workflow: load, change, save, read back ───────────────────────────────────


@pytest.mark.slow
def test_motl_load_change_save_and_read_back_in_browser(dash_duo, suite_app, monkeypatch, tmp_path):
    """Load an EM motl, scale its coordinates, save it in four formats, and read each file back.

    The exported session script, run outside the GUI on the same motl, writes the same four files.
    """
    import numpy as np
    import cryocat.app.provenance as prov
    from cryocat.app import session
    from cryocat.core import cryomotl
    from tests.app.conftest import (
        click, element_text, export_and_replay, form_field_id, grid_rows, open_suite_page, set_props, wait_for,
    )

    # A fresh session, so the exported script holds this workflow only.
    session.close_session()
    prov.clear()
    session.start_session(log_dir=tmp_path)
    monkeypatch.setattr(session, "close_session", session.close_session)
    original = cryomotl.Motl.load(str(_MOTL)).df
    open_suite_page(dash_duo, suite_app, "editor", monkeypatch)

    # Load.
    set_props(dash_duo, {"type": "path-input", "owner": "me-load-motl-path"}, value=str(_MOTL))
    click(dash_duo, "me-load-motl-load-btn")
    rows = wait_for(lambda: len(grid_rows(dash_duo, "me-0-tabv-grid")) == len(original) and grid_rows(dash_duo, "me-0-tabv-grid"),
                    message="the table never showed the loaded motl")
    assert len(rows) == len(original)

    # Change: scale the coordinates by 2 from the operation's form.
    set_props(dash_duo, "me-op-func-select", value="scale_coordinates")
    set_props(dash_duo, form_field_id(dash_duo, "me-op-param", "scaling_factor"), value=2)
    click(dash_duo, "me-op-apply-btn")
    expected_x = sorted(original["x"] * 2)
    wait_for(lambda: sorted(r["x"] for r in grid_rows(dash_duo, "me-0-tabv-grid")) == expected_x,
             message=f"the table never showed the scaled coordinates; status: {element_text(dash_duo, 'me-op-status')!r}")

    # Save in four formats through the slot's save dialog.
    click(dash_duo, "me-0-tabv-save-btn")
    saves = {
        "em": ("emmotl", None, tmp_path / "scaled_1.em"),
        "relion31": ("relion", 3.1, tmp_path / "scaled_2.star"),
        "relion51": ("relion", 5.1, tmp_path / "scaled_3.star"),
        "mod": ("mod", None, tmp_path / "scaled_4.mod"),
    }
    for fmt, version, path in saves.values():
        set_props(dash_duo, "me-0-save-format", value=fmt)
        if version is not None:
            wait_for(lambda: dash_duo.driver.execute_script(
                "var e = document.getElementById('me-0-save-rln-version-topdiv'); return e && e.className.indexOf('hidden') < 0;"),
                message="the RELION options never showed")
            set_props(dash_duo, "me-0-save-rln-version", value=version)
            if version == 3.1:
                set_props(dash_duo, "me-0-save-rln-write-optics", value=True)
        set_props(dash_duo, {"type": "path-input", "owner": "me-0-save-dest"}, value=str(path))
        click(dash_duo, "me-0-save-save-btn")
        wait_for(lambda: path.exists() and str(path) in element_text(dash_duo, "me-0-save-status"),
                 message=f"{fmt} {version}: not saved; status {element_text(dash_duo, 'me-0-save-status')!r}, "
                         f"validation {element_text(dash_duo, 'me-0-save-validation')!r}")

    # Read each file back with the library.
    read = {
        "em": cryomotl.Motl.load(str(saves["em"][2])),
        "relion31": cryomotl.Motl.load(str(saves["relion31"][2]), motl_type="relion", version=3.1),
        "relion51": cryomotl.Motl.load(str(saves["relion51"][2]), motl_type="relion5_1"),
        "mod": cryomotl.Motl.load(str(saves["mod"][2]), motl_type="mod"),
    }
    for name, motl in read.items():
        assert len(motl.df) == len(original), name
        coords = np.sort(motl.get_coordinates()[:, 0])
        np.testing.assert_allclose(coords, np.sort((original["x"] + original["shift_x"]) * 2), atol=1e-3, err_msg=name)
    assert "data_optics" in saves["relion31"][2].read_text()

    # Replay: the exported session script writes the same files.
    pairs = export_and_replay(dash_duo, [path for _, _, path in saves.values()], tmp_path / "session.py")
    loaders = {".em": {}, ".mod": {"motl_type": "mod"}}
    for (gui_file, replayed), (name, (fmt, version, _)) in zip(pairs, saves.items()):
        if replayed.suffix in loaders:
            kwargs = loaders[replayed.suffix]
        else:
            kwargs = {"motl_type": "relion", "version": 3.1} if version == 3.1 else {"motl_type": "relion5_1"}
        gui_df = cryomotl.Motl.load(str(gui_file), **kwargs).df
        replayed_df = cryomotl.Motl.load(str(replayed), **kwargs).df
        np.testing.assert_allclose(replayed_df.to_numpy(float), gui_df.to_numpy(float), err_msg=name)
    session.close_session()


# ── RELION 5: the tomogram table of each loaded motl ─────────────────────────

_RELION5 = Path(__file__).resolve().parents[1] / "test_data" / "motl_data" / "relion5"


def test_each_relion5_load_keeps_its_tomogram_table_in_the_pool_for_saving():
    from cryocat.app.pool import PoolState, get_tomos, remove_motl
    from cryocat.app.components._motlio_ops import save_kwargs_from_store

    app = _page_app()
    load = _callback(app, "route_motl", "me-load-status.children")
    sync = _callback(app, "sync_pool_to_slots", "me-0-rln-tomos-store.data")
    tomos_file = _RELION5 / "motl_warp2_b1_TM_nucleo_Trest_99percyto_2Dparticles_R5_tomograms.star"
    motl_file = _RELION5 / "motl_warp2_b1_TM_nucleo_Trest_99percyto_2Dparticles_R5.star"

    registry, meta, next_id, slot_map = {}, {}, 0, [None] * _N_SLOTS
    for _ in range(2):
        out = load(1, str(motl_file), "relion", {"version": 5.0, "binning": 1.0},
                   tomos_file.read_text(encoding="utf-8"), tomos_file.name,
                   registry, meta, next_id, slot_map, ["open"])
        assert out[-1].startswith("Loaded"), out[-1]
        registry, meta, next_id, slot_map = out[:4]
    first, second = registry
    assert get_tomos(first) is not get_tomos(second)
    assert len(get_tomos(first)) == len(get_tomos(second)) > 0
    assert all("tomo" not in key or key.endswith("filename") for key in meta[first])

    synced = sync(slot_map, meta, registry, *[None] * _N_SLOTS)
    slot_tomos = synced[4 * _N_SLOTS:5 * _N_SLOTS]
    assert slot_tomos[:2] == (first, second)
    kwargs = save_kwargs_from_store({"version": 5.0}, slot_tomos[0])
    assert kwargs["rln_tomos"] == get_tomos(first).to_dict("records")

    remove_motl(PoolState.from_stores(registry, meta, next_id), first)
    assert get_tomos(first) is None and get_tomos(second) is not None
