Command line
=============

.. code-block:: text

   python -m matra --data-dir PATH --email EMAIL <command> ...

``--data-dir`` sets ``MATRA_DATA_DIR`` for that process. ``--email`` sets the Crossref contact address when the subcommand does not take its own ``--email``.

Commands
--------

``run``
   Full pipeline. ``--query`` is required. ``--keywords`` and ``--journals`` are comma-separated lists or a path to a ``.txt`` or ``.csv`` file with one entry per line. ``--skip-extract`` stops after download. ``--force-search`` ignores the cached query.

``keywords``
   Print phrases for ``--query``. ``--keywords`` returns those phrases and does not call a language model.

``search``
   Crossref only. Requires ``--query`` and ``--keywords``.

``download``
   Download XML for ``--query-id``. Optional ``--slug``.

``extract``
   ``extract_from_slug``. Requires ``--slug``. ``--corpus-dir`` overrides the corpus path. ``--force`` rebuilds existing outputs.

``submit``
   SLURM job for download and extraction. Requires ``--query`` and ``--keywords``. ``--query-id`` together with ``--skip-search`` downloads any missing papers and then extracts. ``--skip-search`` alone extracts a slug that is already on disk. ``--partition``, ``--account``, ``--time``, ``--gpus``, ``--cpus``, ``--exclude``, and ``--nodelist`` override the cluster defaults.

``seed``
   Register papers that are already on disk. ``--csv`` is a corpus table with DOI and XML path columns.

``paper-keywords``
   Author keywords from downloaded XML. Requires ``--slug``.

``abstract-ner``
   MatSciBERT named entities on abstracts. Requires ``--slug``. ``--limit`` keeps the first N papers. ``--batch-size`` defaults to 16.

``submit-ner``
   SLURM job for abstract NER. Requires ``--slug``.

``ner-graph``
   HTML co-occurrence graph from an abstract-NER CSV. Requires ``--slug``.

``periodic-table``
   Element-frequency plot from a composition–property CSV. Pass ``--csv`` or ``--slug``.

``relate``
   Relation labels for ``--text`` or a JSON ``--text-file``. ``--use-pos`` assigns entity spans from part-of-speech chunks when ``[E1]`` / ``[E2]`` markers are absent.

``tools``
   Print every registered tool name.

``mcp``
   Start the MCP server on standard input and output.

Every command that returns a result object prints JSON. A failed result exits with status 1.
