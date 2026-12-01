Pipeline
========

``run_pipeline`` runs the full path from a question to a CSV. ``extract_from_slug`` starts from papers that are already downloaded.

``run_pipeline``
----------------

Parameters:

* ``query`` (required) — natural-language request. Also used as the default slug.
* ``keywords`` — Crossref phrases. When omitted, :doc:`tools/literature` calls ``generate_keywords``.
* ``start_date``, ``end_date`` — ``YYYY-MM`` or ``YYYY-MM-DD``. Default is the last five years.
* ``journal_issns`` — ISSN list. Default is every journal in ``matra/data/journals.json``.
* ``force_search`` — ignore a cached query and search again.
* ``skip_extract`` — stop after XML download.
* ``slug`` — run-folder name. Default is a slug of ``query``.

Steps, in order:

1. ``generate_keywords``
2. ``crossref_search``
3. ``download_articles``
4. ``prepare_corpus``
5. ``prepare_tables``
6. ``extract_composition``
7. ``extract_property``
8. ``build_database``

Each step returns ``success``. On failure the pipeline stops and returns the step results collected so far. Finished steps that already wrote their outputs are skipped on a later run unless ``force`` is set on that step.

``extract_from_slug``
---------------------

Use this when ``corpus/`` for a slug is already filled.

* ``slug`` (required)
* ``corpus_dir`` — override. Default is ``$MATRA_DATA_DIR/runs/<slug>/corpus``.
* ``force`` — rebuild corpus, tables, and model outputs even when they exist.

The steps are ``prepare_corpus``, ``prepare_tables``, ``extract_composition``, ``extract_property``, and ``build_database``.

Where files go
--------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Step
     - Main output
   * - ``crossref_search``
     - ``runs/<slug>/dois.csv`` and rows in ``master.db``
   * - ``download_articles``
     - ``runs/<slug>/corpus/<journal>/<PII>/<PII>.xml``
   * - ``prepare_corpus``
     - ``corpus/combined_xmls/<PII>/`` and ``corpus.csv``
   * - ``prepare_tables``
     - ``pkls/infer_table_data_<slug>.pkl``
   * - ``extract_composition``
     - ``pkls/composition_<slug>.pkl``
   * - ``extract_property``
     - ``pkls/property_<slug>.pkl``
   * - ``build_database``
     - ``runs/<slug>/<slug>_composition_property.csv``
