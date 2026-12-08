"""Tests for the Peak Analysis page (ppana.py)."""
from __future__ import annotations

import pytest


@pytest.mark.slow
def test_ppana_page_loads_in_browser(dash_duo, suite_app, monkeypatch):
    """The Peak Analysis page loads, its main components render, and the console shows no errors."""
    from cryocat.app.suite.pages import ppana
    from tests.app.conftest import main_component_ids, open_suite_page

    errors = open_suite_page(dash_duo, suite_app, "pana", monkeypatch)
    missing = [cid for cid in main_component_ids(ppana.layout) if not dash_duo.find_elements(cid, attribute="ID")]
    assert not missing, f"components not rendered: {missing}"
    assert not errors, f"browser errors: {errors}"
