"""Tests for cryocat.app.components.tomoview pure functions.

Metadata helpers take pool handles, not row data.
"""
from __future__ import annotations

import pytest

from cryocat.app.components.tomoview import color_options_from_handle, tomo_items_from_handle


def test_color_options_from_handle_accepts_handle():
    """color_options_from_handle returns dropdown options from a PoolEntry dict."""
    handle = {"numeric_columns": ["x", "y", "score", "tomo_id"], "tomo_ids": [1]}
    opts = color_options_from_handle(handle)
    assert {"label": "x", "value": "x"} in opts
    assert not any(o["value"] == "tomo_id" for o in opts), "tomo_id must be excluded from color opts"


def test_color_options_from_handle_rejects_row_data():
    """color_options_from_handle raises TypeError when passed list[dict] store data."""
    with pytest.raises(TypeError):
        color_options_from_handle([{"x": 1.0, "tomo_id": 1}])


def test_tomo_items_from_handle_accepts_handle():
    """tomo_items_from_handle returns menu items from a PoolEntry dict."""
    handle = {"tomo_ids": [1, 2, 3], "numeric_columns": ["x"]}
    items = tomo_items_from_handle(handle, "test")
    assert len(items) == 3


def test_tomo_items_from_handle_rejects_row_data():
    """tomo_items_from_handle raises TypeError when passed list[dict] store data."""
    with pytest.raises(TypeError):
        tomo_items_from_handle([{"tomo_id": 1}], "test")
