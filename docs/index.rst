MatRA
=====

MatRA is a materials-research agent. It searches Elsevier journals, downloads full text, extracts compositions and properties from tables, and writes a composition–property table.

.. code-block:: text

   natural-language query
       → keywords
       → Crossref
       → Elsevier XML
       → composition and property models
       → composition–property CSV

The same steps are available as a command-line program and as tools on an MCP server, so a Cursor agent (or any other MCP client) can call them.

.. toctree::
   :maxdepth: 2
   :caption: Guide

   installation
   configuration
   quickstart
   pipeline
   cli
   mcp

.. toctree::
   :maxdepth: 2
   :caption: Tools

   tools/index

Output
------

The composition–property CSV has these columns:

.. csv-table::
   :header: "Column", "Meaning"
   :widths: 30, 70

   "Article PII", "Elsevier article identifier"
   "Table No.", "Table index inside that article"
   "ID", "Row label taken from the table"
   "Proxy_ID", "Stable id of the composition–property pair"
   "Composition", "Parsed constituents, amounts, and units"
   "Property", "Property name, value, and unit"
   "Journal_Name", "Journal label stored with the run"

Runs are stored under ``MATRA_DATA_DIR/runs/<slug>/``.
