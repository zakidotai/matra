MCP server
==========

The MCP server exposes every registered tool over stdio. Cursor and other MCP clients launch it as a subprocess.

.. code-block:: bash

   python -m matra mcp

The interpreter must be the Python 3.10+ environment where ``pip install -e .`` was run. Passing ``-m matra`` from a different environment fails with ``No module named matra``.

Project configuration
---------------------

Copy ``examples/mcp.json`` to ``.cursor/mcp.json`` in the project, or to ``~/.cursor/mcp.json`` for every project. Fill in absolute paths.

.. code-block:: json

   {
     "mcpServers": {
       "matra": {
         "command": "/absolute/path/to/matra/.venv/bin/python",
         "args": ["-m", "matra", "mcp"],
         "cwd": "/absolute/path/to/matra",
         "env": {
           "CROSSREF_EMAIL": "you@example.com",
           "ELSEVIER_KEYS_FILE": "/absolute/path/to/keys.txt",
           "MATRA_DATA_DIR": "/absolute/path/to/matra_data",
           "MATRA_EXTRACT_PYTHON": "/absolute/path/to/envs/matra/bin/python",
           "MATRA_MODELS_DIR": "/absolute/path/to/matra/models",
           "MATRA_MATSCIBERT": "/absolute/path/to/matra/models/matscibert",
           "MATRA_CUDA_DEVICE": "0",
           "CUDA_VISIBLE_DEVICES": "0"
         }
       }
     }
   }

Do not commit a filled-in ``.cursor/mcp.json``. Commit ``examples/mcp.json``, which has placeholders only.

After changing the file, reload MCP servers in the client. The process speaks JSON-RPC on stdio. A crash during import closes the connection immediately; the client log line ``No module named matra`` means the ``command`` interpreter does not have MatRA installed.

Adding a tool
-------------

1. Create ``matra/tools/my_tool.py``.
2. Decorate the function with ``@tool(name=..., description=..., parameters=...)``. ``parameters`` is a JSON Schema object.
3. Import the module from ``matra/tools/__init__.py`` so it registers on startup.

The MCP server registers every tool in that registry when it starts. The function's return value must be JSON-serializable. Tool functions return a dict with ``success`` and, on failure, ``error``.
