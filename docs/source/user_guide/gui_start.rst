Starting the GUI
================

CryoCAT comes with a graphical user interface (GUI) that runs in your web browser. The GUI runs as a small local server: you start it from the command line, and then open it in the browser.

Starting the server
-------------------

Once CryoCAT is installed, start the GUI with:

.. code-block:: bash

    cryocatG

You can also start it as a Python module, which does the same thing:

.. code-block:: bash

    python -m cryocat.app.server

When the server is running, open this address in your browser:

.. code-block:: text

    http://127.0.0.1:8050

The first start takes a while, because all pages of the GUI are prepared at once. After that, switching between pages is fast.

To stop the server, press ``Ctrl+C`` in the terminal where it runs.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Option
     - Default
     - What it does
   * - ``--port N``
     - ``8050``
     - The port the server listens on. The address in the browser changes accordingly, e.g. ``http://127.0.0.1:8051`` for ``--port 8051``.
   * - ``--debug``
     - off
     - Turns on Dash's developer tools in the browser, which show callback errors and their tracebacks. Useful when something does not work as expected.
   * - ``--no-threaded``
     - threading on
     - Runs the server with a single thread, so requests are handled one after another. By default the server is multithreaded.

For example, to start a server on port 8051 with the developer tools turned on:

.. code-block:: bash

    cryocatG --port 8051 --debug

To list all options:

.. code-block:: bash

    cryocatG --help

Starting the GUI from Python
----------------------------

The same options are available as parameters of ``run``:

.. code-block:: python

    from cryocat.app import server

    server.run(port=8050, debug=False, threaded=True)

Sessions, tabs and reloading
----------------------------

- **One browser tab per server.** The data you load lives on the server. If you open the same address in a second tab, that tab shows that a session is already open in another tab, and changes nothing. You can take the session over in the new tab with "Start a new session here"; the old tab then shows the notice instead.
- **Reloading the page starts a new session.** Everything loaded in the session, and the session log, is cleared.
- **Two independent sessions** need two servers, each on its own port. Each server keeps its own data:

  .. code-block:: bash

      cryocatG --port 8050
      cryocatG --port 8051

Files are read from and written to the machine the server runs on. In the GUI, type a path into a path field or pick it with the file browser next to it.

Running on a remote machine
---------------------------

The server only listens on ``127.0.0.1``, so it can be reached only from the machine it runs on. To use a server running on a remote machine, for example a cluster login node, forward its port over SSH from your own computer:

.. code-block:: bash

    ssh -L 8050:127.0.0.1:8050 user@remote-machine

Start ``cryocatG`` on the remote machine in that SSH session, and open ``http://127.0.0.1:8050`` in the browser on your own computer.

If several people use the same machine, each of them runs their own server and needs their own port, for example ``--port 8057``. Use the same port number on both sides of the SSH forwarding:

.. code-block:: bash

    ssh -L 8057:127.0.0.1:8057 user@remote-machine
    cryocatG --port 8057
