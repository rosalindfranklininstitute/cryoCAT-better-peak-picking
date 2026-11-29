from cryocat.app.logger import dash_logger

from dash import Input, Output, State, no_update
from cryocat.app.components.relionopts import register_relion_options_callbacks
from cryocat.app.components._motlio_ops import (
    load_motl_from_path,
    load_kwargs_from_store,
)


# ── Load callbacks ────────────────────────────────────────────────────────────


def register_motl_load_callbacks(app, prefix: str):
    import dash
    from dash import ALL as _ALL

    register_relion_options_callbacks(
        app,
        prefix,
        for_load=True,
        type_input_id=f"{prefix}-motl-dropdown",
    )

    @app.callback(
        Output(f"{prefix}-motl-data-store", "data", allow_duplicate=True),
        Output(f"{prefix}-motl-extra-data-store", "data", allow_duplicate=True),
        Output(f"{prefix}-relion-optics-store", "data", allow_duplicate=True),
        Output(f"{prefix}-rln-tomos-store", "data", allow_duplicate=True),
        Output(f"{prefix}-motl-data-type", "data"),
        Output(f"{prefix}-relion-params-store", "data"),
        Output(f"{prefix}-status", "children", allow_duplicate=True),
        Input(f"{prefix}-motl-load-btn", "n_clicks"),
        State({"type": "path-input", "owner": f"{prefix}-motl-path"}, "value"),
        State(f"{prefix}-motl-dropdown", "value"),
        State(f"{prefix}-rln-value", "data"),
        State(f"{prefix}-rln-tomos-store", "data"),
        prevent_initial_call=True,
    )
    def load_motl(n_clicks, path, motl_type, rln_value, rln_tomos):
        if not n_clicks or not path:
            raise dash.exceptions.PreventUpdate
        from cryocat.app.instrument import reset as _reset, start_trace as _start_trace, env_tracing as _env_tracing
        if not _env_tracing:
            _reset()
            _start_trace()
        kwargs = load_kwargs_from_store(rln_value)
        try:
            return *load_motl_from_path(path, motl_type, rln_tomos=rln_tomos, **kwargs), no_update
        except Exception as exc:
            from cryocat.app import session as _session
            from cryocat.app.event import message_event as _msg_event
            version = kwargs.get("rln_version")
            chosen = f"{motl_type} {version}" if version else motl_type
            message = f"Load failed: {path} as {chosen}: {type(exc).__name__}: {exc}"
            dash_logger.write(message, source="error")
            _session.emit(_msg_event(message, level="error"))
            return *(no_update,) * 6, message
