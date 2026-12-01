Literature search and download
==============================

``generate_keywords``
---------------------

Turn a materials question into Crossref phrases. If ``keywords`` is passed, those phrases are returned and no language model is called.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``query``
     - yes
     - Natural-language research request.
   * - ``keywords``
     - no
     - Phrases to use as-is.

Returns ``keywords``, ``source`` (``user`` or ``llm``), and ``error``. The language-model path requires ``MATRA_LLM_BASE_URL``.

``crossref_search``
-------------------

Search Crossref for papers matching keywords. A repeated call with the same slug, keywords, dates, and journals returns the stored DOIs unless ``force_search`` is true.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``query``
     - yes
     - Label for the run. Used as the slug when ``slug`` is omitted.
   * - ``keywords``
     - yes
     - Search phrases. Each phrase is sent to Crossref in quotes.
   * - ``start_date``
     - no
     - ``YYYY-MM`` or ``YYYY-MM-DD``. Default is five years before today.
   * - ``end_date``
     - no
     - Inclusive end date. Same default window as ``start_date``.
   * - ``journal_issns``
     - no
     - ISSN strings. Default is ``matra/data/journals.json``. Ceramics International is ``0272-8842``.
   * - ``force_search``
     - no
     - Ignore the cached query.
   * - ``slug``
     - no
     - Run-folder name.

Requires ``CROSSREF_EMAIL``. Returns ``query_id``, ``slug``, ``n_dois``, ``reused``, ``csv_path``, and a short ``dois_sample``.

``plan_downloads``
------------------

Split the DOIs of one query into papers whose XML is already on disk and papers that still need a download.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``query_id``
     - yes
     - Id returned by ``crossref_search``.

Returns ``already_downloaded``, ``to_download``, and ``needed_dois``. A database row marked downloaded still counts as needed when its ``xml_path`` is missing on this machine.

``download_articles``
---------------------

Download Elsevier full-text XML for DOIs that are not already on disk, and update ``master.db``.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``query_id``
     - yes
     - Id returned by ``crossref_search``.
   * - ``slug``
     - no
     - Run folder. Default is the slug stored on the query.
   * - ``n_workers``
     - no
     - Parallel workers. Default ``N_WORKERS_DOWNLOAD`` (20).

Requires Elsevier keys. XML is written to ``runs/<slug>/corpus/<journal>/<PII>/<PII>.xml``. Returns ``corpus_dir``, ``successful``, ``skipped``, and ``failed``.

``prepare_corpus``
------------------

Read downloaded XML, record DOI, title, abstract, and PII, and copy each article into ``combined_xmls/<PII>/``.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``corpus_dir``
     - yes
     - Directory of journal/PII XML trees.
   * - ``output_csv``
     - no
     - Metadata CSV. Default ``<corpus_dir>/../corpus.csv``.
   * - ``force``
     - no
     - Rebuild when ``combined_xmls`` and ``corpus.csv`` already exist.
   * - ``n_workers``
     - no
     - Parallel workers. Default ``N_WORKERS_XML``.

``extract_paper_keywords``
--------------------------

Read author keywords from ``ce:keyword`` / ``ce:text`` in the downloaded XML. One row per paper. Parsing is parallel.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``slug``
     - yes
     - Run name. Corpus default is ``runs/<slug>/corpus``.
   * - ``corpus_dir``
     - no
     - Override the corpus directory.
   * - ``output_csv``
     - no
     - Default ``runs/<slug>/<slug>_paper_keywords.csv``.
   * - ``n_workers``
     - no
     - Parallel workers.
   * - ``force``
     - no
     - Rewrite the CSV when it already exists.
