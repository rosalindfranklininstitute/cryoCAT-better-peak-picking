"""Shared utilities and fixtures for GUI app tests (T0+).

Utility functions (collect_ids, collect_id_paths) are plain functions, not
fixtures.  They can be imported directly:
    from tests.app.conftest import collect_ids, collect_id_paths
"""

import pytest

# ---------------------------------------------------------------------------
# Component-tree helpers
# ---------------------------------------------------------------------------


def _norm_id(id_val):
    """Normalise a Dash id to a hashable form.

    String ids are returned as-is.  Dict ids (pattern-matching) are converted
    to a sorted tuple of (key, value) pairs so they are hashable and
    comparable regardless of insertion order.
    """
    if isinstance(id_val, dict):
        return tuple(sorted(id_val.items(), key=lambda kv: kv[0]))
    return id_val


def _walk(node, ids: set) -> None:
    """Recursive DFS over a Dash component tree, collecting every id."""
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    if isinstance(node, (list, tuple)):
        for child in node:
            _walk(child, ids)
        return
    # Assume it is a Dash Component.
    node_id = getattr(node, "id", None)
    if node_id is not None:
        ids.add(_norm_id(node_id))
    _walk(getattr(node, "children", None), ids)


def _walk_paths(node, path: list[str], result: dict) -> None:
    """As _walk, but records the path at which each id was found.

    result maps normalised id → list[str] of human-readable paths.
    Multiple entries for the same id mean duplicate ids in the tree.
    """
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    if isinstance(node, (list, tuple)):
        for i, child in enumerate(node):
            _walk_paths(child, path + [f"[{i}]"], result)
        return
    cls = type(node).__name__
    node_id = getattr(node, "id", None)
    if node_id is not None:
        key = _norm_id(node_id)
        label = f"{cls}(id={node_id!r})"
        result.setdefault(key, []).append(" > ".join(path + [label]))
    _walk_paths(getattr(node, "children", None), path + [cls], result)


def make_motl_rows(n: int = 5) -> list[dict]:
    """Return *n* rows in the 20-column Motl format (all zeroes, subtomo_id 1..n)."""
    import numpy as np
    from cryocat.core.cryomotl import Motl
    import pandas as pd

    data = {col: np.zeros(n, dtype=float) for col in Motl.motl_columns}
    data["subtomo_id"] = np.arange(1, n + 1, dtype=float)
    data["tomo_id"] = np.ones(n, dtype=float)
    return pd.DataFrame(data).to_dict("records")


def collect_ids(component) -> set:
    """Walk a Dash component tree; return every id (normalised).

    String ids are returned as-is.  Dict ids are returned as sorted
    (key, value) tuples so they are hashable and set-comparable.
    """
    result: set = set()
    _walk(component, result)
    return result


def collect_id_paths(component) -> dict:
    """Walk a Dash component tree; return {normalised_id: [path_strings]}.

    An id that appears at more than one location has len(paths) > 1 —
    the basis of the duplicate-id check.
    """
    result: dict = {}
    _walk_paths(component, [], result)
    return result


# ---------------------------------------------------------------------------
# App fixtures  (session-scoped: both apps import exactly once per test run)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _session_in_pytest_tmp(tmp_path_factory):
    """Open the GUI session's event stream in pytest's temporary directory, not under HOME.

    Runs before any test imports the suite app, whose own start_session() then
    finds this stream open.
    """
    import cryocat.app.session as _sess

    _sess.close_session()
    _sess.start_session(tmp_path_factory.mktemp("sessions"))
    yield
    _sess.close_session()


# ---------------------------------------------------------------------------
# State-cleaning fixture  (autouse — must run around every test)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_server_state():
    """Clear every server-side singleton between tests.

    Prevents order-dependent results: a test that leaks provenance / logger
    state into its successor would cause failures that appear only when the
    suite runs in that specific order.
    """
    import cryocat.app.provenance as _prov
    import cryocat.app.session as _sess
    from cryocat.app.logger import dash_logger

    yield  # run the test

    # Teardown: reset all mutable singletons.
    _prov.clear()
    dash_logger.clear()
    try:
        from cryocat.app.pool import clear_payloads

        clear_payloads()
    except ImportError:
        pass
    try:
        from cryocat.app.components.motlsink import clear_offered

        clear_offered()
    except ImportError:
        pass
    try:
        from cryocat.app import datapool

        datapool._table_payloads.clear()
    except ImportError:
        pass
    try:
        from cryocat.app.console.execute import _CONSOLE_LOCALS, _add_pending

        _CONSOLE_LOCALS.clear()
        _add_pending.clear()
    except ImportError:
        pass
    # Do NOT call _sess.close_session() — session files are persistent artifacts.
    # Verify the provenance table is empty so any leaking test is caught here.
    assert _prov._producers == {}, "provenance table not empty after test — a test leaked pool state"


# ---------------------------------------------------------------------------
# App fixtures  (session-scoped: both apps import exactly once per test run)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def suite_app():
    """The assembled Dash app from cryocat.app.suite.app."""
    import cryocat.app.suite.app as m

    return m.app


# ---------------------------------------------------------------------------
# Browser helper: open one suite page and collect what went wrong
# ---------------------------------------------------------------------------

# Firefox's webdriver gives no access to the browser console, so the page records
# console.error calls and uncaught errors itself before Dash loads.
#
# React's development warnings (the "Warning: %s" form, e.g. defaultProps) are
# printed by React itself, which Dash serves from its own deps bundles
# (/_dash-component-suites/dash/deps/).  A console.error whose direct caller is
# in those bundles is not recorded; every other one is, including the Dash
# renderer's (dash-renderer/build) and cryoCAT's own.  The caller is the stack
# frame right after this wrapper's console.error frame.
_DASH_DEPS_BUNDLE = "/_dash-component-suites/dash/deps/"
_CONSOLE_CAPTURE = (
    "<script>window.__consoleErrors=[];"
    "(function(){var e=console.error;console.error=function(){"
    "var lines=String(new Error().stack||'').split('\\n');"
    "var i=lines.findIndex(function(l){return l.indexOf('console.error')>=0;});"
    "var caller=lines[i+1]||'';"
    f"if(caller.indexOf('{_DASH_DEPS_BUNDLE}')<0)"
    "{window.__consoleErrors.push(Array.from(arguments).map(String).join(' '));}"
    "e.apply(console,arguments);};"
    "window.addEventListener('error',function(ev){window.__consoleErrors.push(String(ev.message));});"
    "})();</script>"
)

# Components whose children are not in the DOM until opened or selected.
_NOT_RENDERED = {"Modal", "Offcanvas", "Tabs", "Tooltip", "Popover", "Store", "Download", "Interval", "Location"}


def main_component_ids(layout) -> list[str]:
    """String ids of a page's components that are rendered when the page shows."""
    found: list[str] = []

    def _walk(node):
        if node is None or isinstance(node, (str, int, float, bool)):
            return
        if isinstance(node, (list, tuple)):
            for child in node:
                _walk(child)
            return
        if type(node).__name__ in _NOT_RENDERED:
            return
        if isinstance(getattr(node, "id", None), str):
            found.append(node.id)
        _walk(getattr(node, "children", None))

    _walk(layout)
    return found


_FIRST_PAGE_TIMEOUT = 180  # seconds


def open_suite_page(dash_duo, app, tool_id: str, monkeypatch) -> list[str]:
    """Serve the suite app, open the page of *tool_id*, wait until it shows.

    Returns the console errors the page recorded and the Dash dev-tools error count text.
    """
    from cryocat.app import ids
    from cryocat.app.suite.tools import TOOLS

    path = next(t["path"] for t in TOOLS if t["id"] == tool_id)
    monkeypatch.setattr(app, "index_string", app.index_string.replace("<head>", "<head>" + _CONSOLE_CAPTURE, 1))
    dash_duo.start_server(app, debug=True, use_reloader=False, dev_tools_hot_reload=False)
    dash_duo.wait_for_page(url=f"{dash_duo.server_url}{path}")
    # The first page of the full suite takes about a minute to show.
    dash_duo.wait_for_style_to_equal(f"#{ids.page_wrap_id(tool_id)}", "display", "block", timeout=_FIRST_PAGE_TIMEOUT)
    dash_duo.wait_for_style_to_equal("#app-spinner", "display", "none", timeout=_FIRST_PAGE_TIMEOUT)
    errors = list(dash_duo.driver.execute_script("return window.__consoleErrors || []"))
    errors += [f"Dash error count: {e.text}" for e in dash_duo.find_elements(".test-devtools-error-count")]
    return errors


# ---------------------------------------------------------------------------
# Browser helpers for workflow tests: set inputs, click, read grids
# ---------------------------------------------------------------------------

_WORKFLOW_TIMEOUT = 60  # seconds for one step of a workflow to show its result

# An infinite grid can ask for rows only once AG Grid reports it ready (gridReady), which
# needs its UI rendered.  With every page of the suite mounted, the browser renders slowly
# (11-33 frames per second, against 60 for a page alone), and a grid in the suite was
# measured ready 40-60 s after it is first shown; its rows then follow.
SUITE_GRID_TIMEOUT = 120  # seconds


def set_props(dash_duo, component_id, **props) -> None:
    """Set *props* of a component the way a user's input does: through Dash's ``set_props``,
    which updates the component and fires the callbacks listening to those props.

    *component_id* is a string id or a pattern-matching dict id.
    """
    dash_duo.driver.execute_script("window.dash_clientside.set_props(arguments[0], arguments[1]);", component_id, props)


def form_field_id(dash_duo, id_type: str, param: str, timeout: float = _WORKFLOW_TIMEOUT) -> dict:
    """The dict id of the generated form field for *param* in the form of *id_type*, once it is rendered."""
    import json
    import time

    script = (
        "return Array.from(document.querySelectorAll('[id]')).map(e => e.id)"
        ".filter(i => i.startsWith('{'));"
    )
    deadline = time.time() + timeout
    while time.time() < deadline:
        for raw in dash_duo.driver.execute_script(script):
            try:
                parsed = json.loads(raw)
            except ValueError:
                continue
            if parsed.get("type") == id_type and parsed.get("param") == param:
                return parsed
        time.sleep(0.5)
    raise AssertionError(f"no form field {param!r} of {id_type!r} rendered")


def click(dash_duo, component_id: str) -> None:
    """Click the element with the string id *component_id* once it is enabled.

    A DOM click, as the other browser tests use: the element may sit in a
    collapsed accordion item or a closed tab.
    """
    wait_for(
        lambda: dash_duo.driver.execute_script(
            "var e = document.getElementById(arguments[0]); return !!e && !e.disabled;", component_id
        ),
        message=f"{component_id} never became clickable",
    )
    dash_duo.driver.execute_script("document.getElementById(arguments[0]).click();", component_id)


def wait_for(condition, timeout: float = _WORKFLOW_TIMEOUT, message: str = ""):
    """Poll *condition* until it returns a truthy value; return that value."""
    import time

    deadline = time.time() + timeout
    while True:
        value = condition()
        if value:
            return value
        if time.time() > deadline:
            raise AssertionError(message or "condition not met in time")
        time.sleep(0.5)


def element_text(dash_duo, component_id: str) -> str:
    """The visible text of the element with the string id *component_id*, or '' when absent."""
    return dash_duo.driver.execute_script(
        "var e = document.getElementById(arguments[0]); return e ? e.innerText : '';", component_id
    ) or ""


def grid_rows(dash_duo, grid_id: str) -> list[dict]:
    """The rows of the AG Grid *grid_id* that it has loaded, in display order (dash-ag-grid's grid API).

    ``forEachNode`` serves both the client-side and the infinite row model.
    """
    return dash_duo.driver.execute_script(
        "var api = null;"
        "try { api = window.dash_ag_grid.getApi(arguments[0]); } catch (e) { return []; }"
        "if (!api) { return []; }"
        "var rows = []; api.forEachNode(function (n) { if (n.data) { rows.push(n.data); } });"
        "return rows;",
        grid_id,
    ) or []


def navigate(dash_duo, tool_id: str) -> None:
    """Go to the page of *tool_id* through the suite's navigation link, keeping the browser stores."""
    from cryocat.app import ids
    from cryocat.app.suite.tools import TOOLS

    path = next(t["path"] for t in TOOLS if t["id"] == tool_id)
    dash_duo.driver.execute_script(
        "document.querySelector('a[href=\"' + arguments[0] + '\"]').click();", path
    )
    dash_duo.wait_for_style_to_equal(f"#{ids.page_wrap_id(tool_id)}", "display", "block", timeout=_WORKFLOW_TIMEOUT)


def component_props(dash_duo, component_id) -> dict:
    """The current props of a component, from the Dash renderer (``dash_component_api.getLayout``); {} when absent."""
    return dash_duo.driver.execute_script(
        "var l = null;"
        "try { l = window.dash_component_api.getLayout(arguments[0]); } catch (e) { return {}; }"
        "return l ? (l.props || {}) : {};",
        component_id,
    ) or {}


def choose(dash_duo, component_id, value, timeout: float = _WORKFLOW_TIMEOUT) -> None:
    """Pick *value* in a dropdown once its options offer it, and wait until the dropdown holds it.

    A dropdown drops a value that is not among its options, so the options must be there first.
    """
    def offered():
        options = component_props(dash_duo, component_id).get("options") or []
        values = [o.get("value") if isinstance(o, dict) else o for o in options]
        return value in values

    wait_for(offered, timeout, f"{component_id} never offered {value!r}")
    set_props(dash_duo, component_id, value=value)
    wait_for(lambda: component_props(dash_duo, component_id).get("value") == value, timeout,
             f"{component_id} did not keep {value!r}")


def export_and_replay(dash_duo, outputs: list, script_path) -> list[tuple]:
    """Export the session script through the log panel and run it outside the GUI.

    The files the GUI wrote (*outputs*) are first moved aside to ``<stem>.gui<suffix>``,
    so the script writes them again.  Returns ``(gui_file, replayed_file)`` pairs.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    moved = []
    for out in map(Path, outputs):
        aside = out.with_name(f"{out.stem}.gui{out.suffix}")
        out.replace(aside)
        moved.append((aside, out))

    click(dash_duo, "suite-open-log-btn")
    click(dash_duo, "suite-log-export-btn")
    set_props(dash_duo, "suite-log-export-path", value=str(script_path))
    click(dash_duo, "suite-log-export-confirm-btn")
    wait_for(lambda: Path(script_path).exists(),
             message=f"no script exported: {element_text(dash_duo, 'suite-log-export-status')!r}")

    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8",
           "PYTHONPATH": os.pathsep.join([str(repo), os.environ.get("PYTHONPATH", "")])}
    run = subprocess.run([sys.executable, str(script_path)], cwd=str(Path(script_path).parent), env=env,
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    assert run.returncode == 0, f"the exported script failed:\n{run.stdout[-3000:]}\n{run.stderr[-3000:]}"
    return moved
