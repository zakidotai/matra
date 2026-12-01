Batch jobs
==========

Use these when the agent is running on a login node, or when the query is too large to extract interactively. Both submit a SLURM script and return the job id. Partition, account, and wall time come from the arguments or from ``MATRA_SLURM_PARTITION``, ``MATRA_SLURM_ACCOUNT``, and ``MATRA_SLURM_TIME``.

``estimate_job_size``
---------------------

Count the Crossref calls a query would make: keywords × journals × year chunks. Recommends a SLURM job when that count is 40 or more.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``keywords``
     - yes
     - Search phrases.
   * - ``start_date``
     - no
     - Default is the last five years.
   * - ``end_date``
     - no
     - Default is the current month.
   * - ``journal_issns``
     - no
     - Default is the built-in journal list.

Returns ``n_crossref_tasks`` and ``recommend_slurm``.

``submit_slurm_job``
--------------------

Submit a GPU job that downloads papers and runs composition and property extraction.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``query``
     - yes
     - Natural-language label.
   * - ``keywords``
     - yes
     - Crossref phrases.
   * - ``start_date``, ``end_date``
     - no
     - Publication window.
   * - ``journal_issns``
     - no
     - ISSN list.
   * - ``slug``
     - no
     - Run-folder name.
   * - ``query_id``
     - no
     - If search already finished, pass this so the job skips Crossref.
   * - ``skip_search``
     - no
     - Do not search. With ``query_id``, download leftovers and then extract. Without ``query_id``, extract the slug only.
   * - ``force_search``
     - no
     - Search again even if this query is cached.
   * - ``partition``
     - no
     - SLURM partition.
   * - ``time``
     - no
     - Wall time, such as ``0-12:00``.
   * - ``account``
     - no
     - SLURM account. Set this to an account the user can submit to.
   * - ``gpus``
     - no
     - Default 1.
   * - ``cpus``
     - no
     - Default 8.
   * - ``exclude``
     - no
     - Comma-separated nodes to skip. Leave empty if the default node name does not exist on the cluster.
   * - ``nodelist``
     - no
     - Pin the job to one node.

Requires ``CROSSREF_EMAIL``. Returns ``job_id``, ``script_path``, and ``log_dir``. Logs are ``$MATRA_DATA_DIR/slurm/<job name>.<job id>.out`` and ``.err``.

The job runs ``python -m matra extract`` (and download, when requested) with ``MATRA_EXTRACT_PYTHON``. That interpreter must be able to import ``matra`` from the repository checkout, and it must have the CUDA build of DGL.

``submit_abstract_ner_job``
---------------------------

Submit a GPU job that runs abstract NER for one slug. Writes ``<slug>_abstract_ner.csv`` and a SQLite file keyed by PII.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``slug``
     - yes
     - Run whose ``corpus.csv`` should be read.
   * - ``limit``
     - no
     - First N papers only. Omit it for the full corpus.
   * - ``batch_size``
     - no
     - Default 16.
   * - ``model_dir``
     - no
     - NER weights directory.
   * - ``force``
     - no
     - Overwrite an existing NER table.
   * - ``partition``, ``time``, ``account``, ``gpus``, ``cpus``, ``exclude``, ``nodelist``
     - no
     - Same roles as ``submit_slurm_job``. Default wall time is two hours. Default CPU count is 4.
