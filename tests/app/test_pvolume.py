"""Tests for the Mask generation page (pvolume.py).

Covers what the session record holds for masks: nothing while a mask is
created, changed and previewed; its creation and the write when it is written;
its creation, the map read and the write of map × mask when it is applied to a
map.  The record of a write and of an apply replays to the same file.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

_MAP = Path(__file__).resolve().parents[1] / "test_data" / "structure_dataentry_mask.em"


# ── Helpers ─────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _session(tmp_path):
    import cryocat.app.provenance as prov
    from cryocat.app import session

    session.close_session()
    prov.clear()
    session.start_session(log_dir=tmp_path)
    yield
    session.close_session()
    prov.clear()


def _page_app():
    import dash
    from cryocat.app.suite.pages import pvolume

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    pvolume.register_callbacks(app)
    return app


def _callback(app, name: str, output: str):
    """Return the undecorated callback *name* whose output key contains *output*."""
    for key, entry in app.callback_map.items():
        fn = getattr(entry.get("callback"), "__wrapped__", None)
        if fn is not None and fn.__name__ == name and output in key:
            return fn
    raise LookupError(f"no callback {name!r} writing {output!r}")


def _call_events() -> list[dict]:
    from cryocat.app import session

    return [e for e in session.events() if e.get("kind") == "call"]


def _load_with_layers(app, *mask_types: str):
    """Load the test map and add one layer per *mask_type*; return (map_data, meta, layers)."""
    map_data, meta, *_ = _callback(app, "_load_map", "vol-meta-store.data")(1, str(_MAP), 4)
    add = _callback(app, "_add_layer", "vol-selected-layer.data")
    layers: list = []
    for mask_type in mask_types:
        layers, _ = add(1, mask_type, layers, meta)
    return map_data, meta, layers


def _replay() -> None:
    from cryocat.app import session
    from cryocat.app.record.script import render_script

    exec(compile(render_script(session.events()), "<replay>", "exec"), {})


# ── Session record ──────────────────────────────────────────────────────────


def test_creating_and_changing_a_mask_records_nothing():
    app = _page_app()
    before = len(_call_events())
    map_data, meta, layers = _load_with_layers(app, "sphere", "cylinder")
    layers = _callback(app, "_save_layer_params", "vol-mask-layers.data")(
        [7], [], [], [{"type": "vol-lp-slider", "param": "radius"}], [], [], layers[0]["id"], layers,
    )
    _callback(app, "_extract_layers", "vol-mask-mesh.data")(layers, "union", "result", 0.5, map_data)
    _callback(app, "_extract_layers", "vol-mask-mesh.data")(layers, "union", "layers", 0.5, map_data)
    assert len(_call_events()) == before


def test_writing_a_mask_records_its_creation_and_the_write(tmp_path):
    from cryocat.core import cryomap

    app = _page_app()
    _, meta, layers = _load_with_layers(app, "sphere", "cylinder")
    out = tmp_path / "mask.em"
    status = _callback(app, "_create_mask", "vol-create-status.children")(
        1, str(out), 1.0, layers, meta, "union", 0.5,
    )
    assert status.startswith("Mask created"), status

    sphere, cylinder, union, write = _call_events()
    assert sphere["fn"] == "cryocat.core.cryomask.spherical_mask"
    assert cylinder["fn"] == "cryocat.core.cryomask.cylindrical_mask"
    assert union["fn"] == "cryocat.core.cryomask.union"
    assert union["kwargs_src"]["mask_list"] == f"[{sphere['assign_to']}, {cylinder['assign_to']}]"
    assert write["fn"] == "cryocat.core.cryomap.write"
    assert write["kwargs_src"]["data_to_write"] == union["assign_to"]

    gui_mask = np.array(cryomap.read(str(out)))
    out.unlink()
    _replay()
    np.testing.assert_array_equal(np.array(cryomap.read(str(out))), gui_mask)


def test_applying_an_unsaved_mask_records_its_creation_and_the_apply_step(tmp_path):
    from cryocat.core import cryomap

    app = _page_app()
    _, meta, layers = _load_with_layers(app, "sphere")
    out = tmp_path / "masked.em"
    status = _callback(app, "_apply_mask", "vol-apply-status.children")(
        1, str(out), 1.0, layers, meta, "union", 0.5,
    )
    assert status.startswith("Masked volume saved"), status

    sphere, read, write = _call_events()
    assert sphere["fn"] == "cryocat.core.cryomask.spherical_mask"
    for param in ("mask_size", "radius", "center", "gaussian"):
        assert param in sphere["kwargs_src"]
    assert read["fn"] == "cryocat.core.cryomap.read"
    assert read["kwargs_src"]["input_map"] == repr(str(_MAP))
    assert write["fn"] == "cryocat.core.cryomap.write"
    assert write["kwargs_src"]["data_to_write"] == f"{read['assign_to']} * {sphere['assign_to']}"

    gui_map = np.array(cryomap.read(str(out)))
    out.unlink()
    _replay()
    np.testing.assert_array_equal(np.array(cryomap.read(str(out))), gui_map)


# ── Browser ─────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_pvolume_page_loads_in_browser(dash_duo, suite_app, monkeypatch):
    """The Mask generation page loads, its main components render, and the console shows no errors."""
    from cryocat.app.suite.pages import pvolume
    from tests.app.conftest import main_component_ids, open_suite_page

    errors = open_suite_page(dash_duo, suite_app, "volume", monkeypatch)
    missing = [cid for cid in main_component_ids(pvolume.layout) if not dash_duo.find_elements(cid, attribute="ID")]
    assert not missing, f"components not rendered: {missing}"
    assert not errors, f"browser errors: {errors}"


# ── Workflow: create a spherical mask, write it, replay the record ────────────


@pytest.mark.slow
def test_spherical_mask_written_recorded_and_replayed_in_browser(dash_duo, suite_app, monkeypatch, tmp_path):
    """Create a spherical mask on the test map, preview it, write it, and read the file back.

    The record holds the mask's creation and the write, and nothing for what was only
    previewed; the exported session script, run outside the GUI, writes the same file.
    """
    from cryocat.core import cryomap
    from cryocat.app.suite.pages import pvolume
    from tests.app.conftest import (
        click, component_props, element_text, export_and_replay, open_suite_page, set_props, wait_for,
    )

    open_suite_page(dash_duo, suite_app, "volume", monkeypatch)
    set_props(dash_duo, {"type": "path-input", "owner": "vol-path-input"}, value=str(_MAP))
    click(dash_duo, "vol-load-btn")
    meta = wait_for(lambda: component_props(dash_duo, "vol-meta-store").get("data"),
                    message=f"map not loaded: {element_text(dash_duo, 'vol-load-status')!r}")

    calls_before = len(_call_events())
    set_props(dash_duo, "vol-add-type-dropdown", value="sphere")
    click(dash_duo, "vol-add-layer-btn")
    wait_for(lambda: len(component_props(dash_duo, "vol-mask-layers").get("data") or []) == 1,
             message="the layer was not added")
    # Preview the combined result: a mask that is only previewed leaves no trace.
    set_props(dash_duo, "vol-view-mode", value="result")
    wait_for(lambda: component_props(dash_duo, "vol-view-mode").get("value") == "result")
    assert len(_call_events()) == calls_before, "creating and previewing a mask reached the record"

    out = tmp_path / "mask.em"
    set_props(dash_duo, {"type": "path-input", "owner": "vol-output-path-input"}, value=str(out))
    click(dash_duo, "vol-create-btn")
    wait_for(lambda: out.exists() and "Mask created" in element_text(dash_duo, "vol-create-status"),
             message=f"mask not written: {element_text(dash_duo, 'vol-create-status')!r}")

    # The file is the library's spherical mask for the layer.
    (layer,) = component_props(dash_duo, "vol-mask-layers").get("data")
    fn, kwargs = pvolume._full_layer_call(layer, meta["shape_full"], float(meta.get("bin_factor", 1)), meta.get("path"), 0.5)
    written = np.array(cryomap.read(str(out)))
    np.testing.assert_array_equal(written, np.asarray(fn(**kwargs), dtype=written.dtype))

    # The record: the mask's creation, then the write; nothing else.
    sphere, write = _call_events()[calls_before:]
    assert sphere["fn"] == "cryocat.core.cryomask.spherical_mask"
    assert write["fn"] == "cryocat.core.cryomap.write"

    # The exported script, run outside the GUI on the same map, writes the same file.
    (gui_file, replayed), = export_and_replay(dash_duo, [out], tmp_path / "session.py")
    np.testing.assert_array_equal(np.array(cryomap.read(str(replayed))), np.array(cryomap.read(str(gui_file))))
