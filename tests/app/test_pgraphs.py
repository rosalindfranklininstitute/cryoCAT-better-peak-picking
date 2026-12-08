"""Tests for the Graphs page (pgraphs.py)."""
from __future__ import annotations

import pytest


@pytest.mark.slow
def test_pgraphs_page_loads_in_browser(dash_duo, suite_app, monkeypatch):
    """The Graphs page loads, its main components render, and the console shows no errors."""
    from cryocat.app.suite.pages import pgraphs
    from tests.app.conftest import main_component_ids, open_suite_page

    errors = open_suite_page(dash_duo, suite_app, "graphs", monkeypatch)
    missing = [cid for cid in main_component_ids(pgraphs.layout) if not dash_duo.find_elements(cid, attribute="ID")]
    assert not missing, f"components not rendered: {missing}"
    assert not errors, f"browser errors: {errors}"
