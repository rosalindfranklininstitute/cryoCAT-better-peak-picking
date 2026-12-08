"""
Entry point for the cryoCAT Dash application.

Tango twist analysis is now served as a tab inside the suite (at /tango).
The separate tango Dash app and DispatcherMiddleware have been removed.

Usage:
    python -m cryocat.app.server [--debug] [--no-threaded]
    cryocatG [--debug] [--no-threaded]

``--debug`` turns on Dash's debug mode (dev tools); it is off by default.
``--no-threaded`` serves one request at a time; by default requests are
served in threads, so a slow callback does not hold back the others.

The server binds to 127.0.0.1 (localhost) only.  Do NOT expose it on 0.0.0.0
or through a multi-worker process manager: the GUI console allows arbitrary
Python execution as the current user.
"""

from werkzeug.serving import run_simple

from cryocat.app import session as _session

_session.start_session()

from cryocat.app import discovery as _discovery

_discovery.load_registry()

from cryocat.app.suite.app import app as suite_app

application = suite_app.server


def run(debug: bool = False, threaded: bool = True, port: int = 8050) -> None:
    """Serve the suite on 127.0.0.1, port *port*.

    Parameters
    ----------
    debug : bool, default=False
        Dash's debug mode (dev tools).  Werkzeug's interactive debugger stays
        off either way: the GUI console already runs arbitrary code.
    threaded : bool, default=True
        Serve requests in threads, so a slow callback does not hold back the others.
    port : int, default=8050
        Port to serve on.  A server on another port is a second, independent
        server, with its own session and data.
    """
    suite_app.enable_dev_tools(debug=debug)
    run_simple(
        "127.0.0.1",
        port,
        application,
        use_reloader=False,
        use_debugger=False,
        threaded=threaded,
    )


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: ``--debug``, ``--no-threaded`` and ``--port`` set :func:`run`'s options."""
    import argparse

    parser = argparse.ArgumentParser(prog="cryocatG", description="Start the cryoCAT GUI on http://127.0.0.1:<port>.")
    parser.add_argument("--debug", action="store_true", help="turn on Dash's debug mode (dev tools)")
    parser.add_argument("--no-threaded", dest="threaded", action="store_false",
                        help="serve one request at a time instead of in threads")
    parser.add_argument("--port", type=int, default=8050, help="port to serve on (default: 8050)")
    args = parser.parse_args(argv)
    run(debug=args.debug, threaded=args.threaded, port=args.port)


if __name__ == "__main__":
    main()
