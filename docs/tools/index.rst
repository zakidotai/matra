Tools
=====

Tools are plain Python functions registered with ``@tool``. The command line, ``run_pipeline``, and the MCP server all call the same functions.

.. toctree::
   :maxdepth: 1

   literature
   extraction
   analysis
   jobs

Each tool returns a dict. ``success`` is false and ``error`` is set when the step cannot run. Steps that find their output already on disk return ``success: true`` and ``skipped: true``.
