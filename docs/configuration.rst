Configuration
=============

Environment variables override paths and credentials. The agent process and the extraction subprocess both read them. Set them in the shell, or in the MCP server ``env`` block.

Credentials
-----------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Variable
     - Purpose
   * - ``CROSSREF_EMAIL``
     - Contact email sent to the Crossref API. Required for search.
   * - ``ELSEVIER_API_KEYS``
     - Comma-separated Elsevier full-text keys.
   * - ``ELSEVIER_KEYS_FILE``
     - Path to a text file with one Elsevier key per line. Used when ``ELSEVIER_API_KEYS`` is unset. A file named ``keys.txt`` in the repository root is also read.

Paths
-----

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Variable
     - Purpose
   * - ``MATRA_DATA_DIR``
     - Master SQLite database and per-run folders. Default ``./matra_data``.
   * - ``MATRA_MODELS_DIR``
     - Directory of GNN weight files. Default ``<repo>/models``.
   * - ``MATRA_MATSCIBERT``
     - Local MatSciBERT directory. If unset, MatRA uses ``models/matscibert`` when ``config.json`` is there, otherwise the Hub id ``m3rg-iitd/matscibert``.
   * - ``MATRA_EXTRACT_PYTHON``
     - Python interpreter that has PyTorch, CUDA DGL, and Transformers.
   * - ``MATRA_MATSKRAFT_DIR``
     - Checkout of the MatSKRAFT code. Default ``<repo>/MatSKRAFT``.
   * - ``MATRA_CACHE_DIR``
     - Hugging Face and tokenizer cache.

GPU and batch jobs
-------------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Variable
     - Purpose
   * - ``MATRA_CUDA_DEVICE``
     - GPU index. Default ``0``.
   * - ``CUDA_VISIBLE_DEVICES``
     - Devices visible to PyTorch. Set this to the same index. An empty value can make PyTorch report that no GPU exists.
   * - ``MATRA_SLURM_PARTITION``
     - Default partition for ``submit_slurm_job``. The built-in default ``a100`` is specific to one cluster.
   * - ``MATRA_SLURM_ACCOUNT``
     - Default SLURM account. The built-in default ``mshiel10_gpu`` is specific to one allocation; set the account your site actually grants.
   * - ``MATRA_SLURM_TIME``
     - Default wall time, for example ``0-12:00``.
   * - ``MATRA_SLURM_EXCLUDE``
     - Nodes to skip. Leave this empty on clusters that do not have the default excluded node.

Search throughput
-----------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Variable
     - Purpose
   * - ``CROSSREF_DELAY``
     - Seconds between Crossref requests. Default ``2``.
   * - ``N_WORKERS_DOWNLOAD``
     - Parallel Elsevier downloads. Default ``20``.
   * - ``N_WORKERS_XML``
     - Parallel XML parsing. Falls back to ``SLURM_CPUS_PER_TASK``, then ``8``.

Optional keyword model
----------------------

``generate_keywords`` calls an OpenAI-compatible server only when you do not pass keywords yourself.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Variable
     - Purpose
   * - ``MATRA_LLM_BASE_URL``
     - Server origin, without a trailing ``/v1``.
   * - ``MATRA_LLM_MODEL``
     - Model name. Default ``llama3-8b-instruct``.
   * - ``MATRA_LLM_API_KEY``
     - Bearer token. Default ``EMPTY``.

Data directory layout
---------------------

.. code-block:: text

   $MATRA_DATA_DIR/
     master.db
     runs/<slug>/
       dois.csv
       corpus.csv
       corpus/
         combined_xmls/<PII>/<PII>.xml
       pkls/
         infer_table_data_<slug>.pkl
         composition_<slug>.pkl
         property_<slug>.pkl
       <slug>_composition_property.csv

``master.db`` records queries, DOIs, and download status so the same search or paper is not repeated.
