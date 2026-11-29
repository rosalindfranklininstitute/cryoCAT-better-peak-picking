"""Suite Dash app — multi-tool workspace built around a shared motl pool.

This module owns:
  * the suite-global **motl pool** stores (``pool-*``) — declared at app level
    so they survive tool/route changes and are readable by every tool;
  * the **router** — CSS-toggles which pre-mounted page is visible (no DOM
    destruction on navigation);
  * the **tool selector** — top-nav pills rendered from the ``TOOLS`` registry.

Each tool is a page module exposing ``layout`` (attribute) and
``register_callbacks(app)``. See :mod:`cryocat.app.suite.tools`.
"""

import importlib
import uuid

# Start the session stream now so events are captured when running standalone
# (server.py calls this before importing us; start_session() is idempotent).
from cryocat.app import session as _session

_session.start_session()

from cryocat.app import discovery as _discovery

_discovery.load_registry()

import dash
from dash import html, dcc, ctx, no_update, Input, Output, State
import dash_bootstrap_components as dbc

from cryocat.app import ids, styles
from cryocat.app.suite.tools import TOOLS, DEFAULT_PATH
from cryocat.app.components.graphsettings import (
    get_graph_settings_components,
    register_graph_settings_callbacks,
)
from cryocat.app.components.logpanel import get_log_panel, register_log_panel_callbacks
from cryocat.app.components.consoleui import (
    get_console_offcanvas,
    get_console_toggle_btn,
    register_console_callbacks,
)
from cryocat.app.components.filebrowser import (
    get_file_browser,
    register_file_browser_callbacks,
)
from cryocat.app.components.pathfield import register_path_field_callbacks
from cryocat.app.components.rotationmodal import (
    get_rotation_modal,
    register_rotation_modal_callbacks,
)
from cryocat.app.components.orientmodal import (
    get_orient_modal,
    register_orient_modal_callbacks,
)
from cryocat.app.components.varpicker import (
    get_var_picker_modal,
    register_var_picker_callbacks,
)
from cryocat.app.components.customel import register_customel_callbacks

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    requests_pathname_prefix="/",
    routes_pathname_prefix="/",
    suppress_callback_exceptions=True,
)

from cryocat.app.instrument import instrument, hook_flask

instrument(app)
hook_flask(app.server)

# ── Suite-global motl pool ──────────────────────────────────────────────────────
# The pool is the shared spine across all tools: a small, soft-sized set of
# loaded motls. Declared here (app level) so the data persists across route
# changes and every tool can read/write it. ``motl_id`` is a stable string key
# (``motl-<n>`` using the ``pool-next-id`` counter) — there is no fixed slot cap.
POOL_STORES = [
    dcc.Store(id=ids.POOL_REGISTRY, data={}),  # { motl_id: {label, …} }
    dcc.Store(id=ids.POOL_META, data={}),  # { motl_id: <relion …> }
    dcc.Store(id=ids.POOL_NEXT_ID, data=0),  # incrementing counter
    dcc.Store(id=ids.POOL_GROUPS, data={"groups": {}, "next_id": 0}),  # group handles
    # pool-motls and pool-extra removed — row data lives in pool._payloads (server-side)
    dcc.Store(id=ids.DATA_POOL_REGISTRY, data={}),  # { data_id: DataEntry as dict }
    dcc.Store(id=ids.DATA_POOL_NEXT_ID, data=0),   # monotone counter for stable data_id
    dcc.Store(id=ids.DATA_POOL_REVS,    data={}),  # { data_id: int } — shared revision map
    dcc.Store(id=ids.DATA_POOL_SELECTED, data=None),  # data_id the Tables page shows next
    dcc.Store(id=ids.GRAPH_POOL_REGISTRY, data={}),  # { graph_id: {graph_id, label, kind} }
    dcc.Store(id=ids.GRAPH_POOL_NEXT_ID, data=1),  # monotone counter for stable graph_id
    dcc.Store(id="app-spinner-loading", data=True),   # True while initial page load is pending
    dcc.Store(id="app-spinner-active",  data=False),  # True while an operation is running
]


# ── Tool pages ──────────────────────────────────────────────────────────────────
_PAGES = {t["id"]: importlib.import_module(t["module"]) for t in TOOLS}
_DEFAULT_ID = next(t["id"] for t in TOOLS if t["path"] == DEFAULT_PATH)


def _resolve_active_tool(pathname: str) -> str:
    """Map a URL pathname to a tool id; unknown paths fall back to the default."""
    if not pathname:
        return _DEFAULT_ID
    path = pathname.rstrip("/") or DEFAULT_PATH
    for t in TOOLS:
        if t["path"] == path:
            return t["id"]
    return _DEFAULT_ID


def _tool_selector(active_id: str):
    """Top-nav pills, rendered from the TOOLS registry."""
    return dbc.Nav(
        [dbc.NavLink(t["label"], href=t["path"], active=(t["id"] == active_id)) for t in TOOLS],
        pills=True,
        className="suite-nav",
    )


def _page_wrappers():
    """Build all page layouts, each in a stable Div; all hidden initially."""
    return [
        html.Div(
            _PAGES[t["id"]].layout,
            id=ids.page_wrap_id(t["id"]),
            style={"display": "none"},
        )
        for t in TOOLS
    ]


# ── Layout ──────────────────────────────────────────────────────────────────────
app.layout = dbc.Container(
    [
        dcc.Location(id=ids.SUITE_URL),
        dcc.Store(id=ids.SUITE_SESSION),
        dcc.Store(id=ids.SUITE_TAB, storage_type="session"),
        dbc.Modal(
            [
                dbc.ModalHeader(dbc.ModalTitle("Session open in another tab"), close_button=False),
                dbc.ModalBody(
                    "This cryoCAT server already has a session open in another browser tab. "
                    "This tab changes nothing; use the other tab. Starting a new session here "
                    "ends the other tab's session and clears its data."
                ),
                dbc.ModalFooter(
                    dbc.Button("Start a new session here", id=ids.SUITE_TAKE_OVER, color=styles.BTN_NEUTRAL, size="sm")
                ),
            ],
            id=ids.SUITE_OTHER_TAB,
            is_open=False,
            backdrop="static",
            keyboard=False,
            centered=True,
        ),
        *POOL_STORES,
        get_file_browser(),
        get_rotation_modal(),
        get_orient_modal(),
        *get_var_picker_modal(),
        *get_graph_settings_components(),
        *get_log_panel("suite-log"),
        *get_console_offcanvas("suite-console"),
        html.Div(
            [
                html.Div(id=ids.SUITE_TOOL_SELECTOR, style={"flex": "1"}),
                get_console_toggle_btn("suite-console"),
                dbc.Button(
                    "Show log",
                    id="suite-open-log-btn",
                    color="secondary",
                    size="sm",
                    style={"alignSelf": "center", "marginRight": "0.5rem"},
                ),
            ],
            className="suite-nav-bar",
            style={"display": "flex", "alignItems": "center"},
        ),
        html.Div(
            id="app-spinner",
            className="app-spinner",
            children=[
                html.Div(
                    [
                        html.Img(src="/assets/frame1.png", className="spinner-frame frame1"),
                        html.Img(src="/assets/frame2.png", className="spinner-frame frame2"),
                    ],
                    className="spinner-default",
                ),
                html.Div(
                    [
                        html.Img(src="/assets/tango_frame1.png", className="spinner-frame tframe1"),
                        html.Img(src="/assets/tango_frame2.png", className="spinner-frame tframe2"),
                    ],
                    className="spinner-tango",
                ),
                html.Div(
                    "Loading cryoCAT…",
                    id="suite-startup-indicator",
                    style={"color": "#888", "fontStyle": "italic"},
                ),
            ],
        ),
        html.Div(
            [
                *_page_wrappers(),
            ],
            id=ids.SUITE_PAGE_CONTENT,
        ),
    ],
    fluid=True,
    className="p-0",
)


# ── Router ──────────────────────────────────────────────────────────────────────
# All pages are mounted once at startup. Navigation only toggles display style —
# no React tree is destroyed, so in-page state is fully preserved across routes.
_route_outputs = [Output(ids.page_wrap_id(t["id"]), "style") for t in TOOLS] + [
    Output(ids.SUITE_TOOL_SELECTOR, "children"),
    Output("suite-startup-indicator", "style"),
    Output("app-spinner-loading", "data"),
]


@app.callback(*_route_outputs, Input(ids.SUITE_URL, "pathname"))
def _route(pathname):
    active_id = _resolve_active_tool(pathname)
    styles = [{"display": "block"} if t["id"] == active_id else {"display": "none"} for t in TOOLS]
    return *styles, _tool_selector(active_id), {"display": "none"}, False


# ── Session ─────────────────────────────────────────────────────────────────────
# The server holds one session, owned by one browser tab.  A page load of that
# tab (a reload) starts a new session, as the pool stores already do on the
# client: new event stream, empty log buffer and provenance record, and none of
# the old session's server-side pool payloads, working copies or console
# variables.  A tab opened while another tab owns the session changes nothing
# and says so, unless the user starts a new session there.

# Id of the browser tab that owns the server's session (None before the first page load).
_session_tab: list[str | None] = [None]


@app.callback(
    Output(ids.SUITE_SESSION, "data"),
    Output(ids.SUITE_TAB, "data"),
    Output(ids.SUITE_OTHER_TAB, "is_open"),
    Input(ids.SUITE_URL, "id"),
    Input(ids.SUITE_TAKE_OVER, "n_clicks"),
    State(ids.SUITE_TAB, "data"),
)
def _new_session(_, _take_over, tab):
    take_over = ctx.triggered_id == ids.SUITE_TAKE_OVER
    if not take_over and _session_tab[0] is not None and tab != _session_tab[0]:
        return no_update, no_update, True
    tab = tab or uuid.uuid4().hex
    _session_tab[0] = tab
    return _restart_server_session(), tab, False


def _restart_server_session() -> str:
    """Start a new session and clear the old one's server-side state; return the new session id."""
    from cryocat.app import datapool, graphpool, pool, provenance as _prov
    from cryocat.app.console import execute as _console
    from cryocat.app.logger import dash_logger
    from cryocat.app.suite.pages import _wcopy

    path = _session.restart_session()
    dash_logger.clear()
    _prov.clear()
    pool.clear_payloads()
    datapool.clear_payloads()
    graphpool.clear_payloads()
    _wcopy.clear_all()
    _console.clear()
    return path.stem


# ── Callback registration ───────────────────────────────────────────────────────
# Registered once, up front. All page IDs are live from the start because every
# page is mounted in the layout — suppress_callback_exceptions is still set as a
# safety net but is no longer strictly required.
register_file_browser_callbacks(app)
register_path_field_callbacks(app)
register_rotation_modal_callbacks(app)
register_orient_modal_callbacks(app)
register_var_picker_callbacks(app)
register_graph_settings_callbacks(app)
register_customel_callbacks(app)
register_log_panel_callbacks(app, "suite-log", open_btn_id="suite-open-log-btn")
register_console_callbacks(app, "suite-console")
for _t in TOOLS:
    _PAGES[_t["id"]].register_callbacks(app)

# Spinner — show during initial load and while an operation is running.
app.clientside_callback(
    """
    function(loading, active) {
        return {display: (loading || active) ? 'block' : 'none'};
    }
    """,
    Output("app-spinner", "style"),
    Input("app-spinner-loading", "data"),
    Input("app-spinner-active", "data"),
)

# W1 — centralized body[data-tool] setter so CSS palette scoping works for all tools.
# Output to suite-url.hash is a dummy (returns no_update); hash is not used anywhere.
app.clientside_callback(
    """
    function(pathname) {
        var tool = (pathname || '').replace(/^\\//, '').split('/')[0] || 'motl';
        document.body.dataset.tool = tool;
        return window.dash_clientside.no_update;
    }
    """,
    Output(ids.SUITE_URL, "hash"),
    Input(ids.SUITE_URL, "pathname"),
)


if __name__ == "__main__":
    app.run(debug=False)
    # app.run(debug=True, use_reloader=False)
