"""Tests for cryocat.app.components.tabletomotl.

Covers the write / create buttons: they are enabled only when a target motl is
picked and, when the page gives its readiness, the page has its source.  One
callback sets their ``disabled``.
"""
from __future__ import annotations

import pytest


def _app(ready: bool):
    """A page with one table-to-motl panel, its source store, and buttons that set target and readiness."""
    import dash
    from dash import Input, Output, dcc, html
    from cryocat.app import ids
    from cryocat.app.suite.app import POOL_STORES
    from cryocat.app.components.tabletomotl import get_table_to_motl, register_table_to_motl_callbacks

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    app.layout = html.Div([
        *POOL_STORES,
        dcc.Store(id="t-src"),
        dcc.Store(id="t-ready"),
        html.Button("target", id="t-target-btn"),
        html.Button("ready", id="t-ready-btn"),
        get_table_to_motl("t"),
    ])
    register_table_to_motl_callbacks(
        app, "t", source_store_id="t-src", resolve_df=lambda data: None,
        ready_store_id="t-ready" if ready else None,
    )

    # The target dropdown keeps only values among its options, which list the
    # motl pool: put motl_1 into the pool, then pick it once it is offered.
    @app.callback(
        Output(ids.POOL_REGISTRY, "data", allow_duplicate=True),
        Input("t-target-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def _add_target(_):
        return {"motl_1": {"label": "motl_1"}}

    @app.callback(
        Output("t-ttm-target-motl", "value", allow_duplicate=True),
        Input("t-ttm-target-motl", "options"),
        prevent_initial_call=True,
    )
    def _pick_target(options):
        return "motl_1" if options else dash.no_update

    @app.callback(
        Output("t-ready", "data"),
        Input("t-ready-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def _make_ready(_):
        return {"ready": True, "reason": "Targets query motl: motl_1"}

    return app


def _gates(app, prefix: str) -> list[dict]:
    """The callbacks that write the write / create buttons' ``disabled``."""
    return [
        c for c in app._callback_list
        if f"{prefix}-ttm-write-btn.disabled" in c["output"] or f"{prefix}-ttm-create-btn.disabled" in c["output"]
    ]


def test_one_callback_gates_the_buttons_on_target_and_readiness():
    gates = _gates(_app(ready=True), "t")
    assert len(gates) == 1
    inputs = [f"{i['id']}.{i['property']}" for i in gates[0]["inputs"]]
    assert inputs == ["t-ttm-target-motl.value", "t-ready.data"]
    for out in ("t-ttm-write-btn.disabled", "t-ttm-create-btn.disabled"):
        assert out in gates[0]["output"]


def test_without_readiness_only_the_target_gates_the_buttons():
    gates = _gates(_app(ready=False), "t")
    assert len(gates) == 1
    assert [f"{i['id']}.{i['property']}" for i in gates[0]["inputs"]] == ["t-ttm-target-motl.value"]


def test_suite_pages_have_one_gate_each():
    """NN, TANGO, Surfaces and Complexes: the component's callback is the only one."""
    import cryocat.app.suite.app as suite

    for prefix in ("nn-ttm", "tango-ttm", "surfaces-ttm", "cpx-ttm"):
        assert len(_gates(suite.app, prefix)) == 1, prefix


def _disabled(dash_duo) -> tuple[bool, bool]:
    return tuple(
        dash_duo.find_element(f"#t-ttm-{b}-btn").get_attribute("disabled") is not None
        for b in ("write", "create")
    )


@pytest.mark.slow
def test_buttons_enabled_only_with_target_and_readiness_in_browser(dash_duo):
    from dash.testing.wait import until

    dash_duo.start_server(_app(ready=True))
    dash_duo.wait_for_element("#t-target-btn")
    until(lambda: _disabled(dash_duo) == (True, True), 10, msg="buttons not disabled at start")
    dash_duo.find_element("#t-target-btn").click()
    until(lambda: dash_duo.find_element("#t-ttm-write-btn").get_attribute("title") != "", 10)
    assert _disabled(dash_duo) == (True, True), "a target alone must not enable the buttons"
    dash_duo.find_element("#t-ready-btn").click()
    until(lambda: _disabled(dash_duo) == (False, False), 10, msg="target + readiness did not enable the buttons")
    assert dash_duo.find_element("#t-ttm-write-btn").get_attribute("title") == "Targets query motl: motl_1"


@pytest.mark.slow
def test_without_readiness_the_target_enables_the_buttons_in_browser(dash_duo):
    from dash.testing.wait import until

    dash_duo.start_server(_app(ready=False))
    dash_duo.wait_for_element("#t-target-btn")
    until(lambda: _disabled(dash_duo) == (True, True), 10, msg="buttons not disabled at start")
    dash_duo.find_element("#t-target-btn").click()
    until(lambda: _disabled(dash_duo) == (False, False), 10, msg="the target did not enable the buttons")
