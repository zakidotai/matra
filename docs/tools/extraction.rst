Table extraction
================

These steps need the extraction environment (``MATRA_EXTRACT_PYTHON``), MatSciBERT on disk, and the GNN weight files. They are safe to call from the agent process: the heavy work is a subprocess of the extraction interpreter.

``prepare_tables``
------------------

Parse ``combined_xmls`` into the pickles the MatSKRAFT models read: paper text, tables, MatSciBERT tokens, and regex features.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``combined_dir``
     - yes
     - ``combined_xmls`` directory from ``prepare_corpus``.
   * - ``slug``
     - yes
     - Used in the pickle file names.
   * - ``out_dir``
     - no
     - Default ``runs/<slug>/pkls``.
   * - ``force``
     - no
     - Rebuild when ``infer_table_data_<slug>.pkl`` already exists.
   * - ``n_workers``
     - no
     - Parallel XML workers.

Returns ``data_file`` (the infer-table pickle), ``text_pkl``, ``regex_pkl``, ``n_tables``, and ``n_papers``. Papers with no tables are dropped from the table pickle and listed in the log. Tokenization uses the local MatSciBERT directory and does not download weights at runtime.

``extract_composition``
-----------------------

Run composition GNN 1, GNN 2, and merge them into ``composition_<slug>.pkl``.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``data_file``
     - yes
     - ``infer_table_data`` pickle from ``prepare_tables``.
   * - ``slug``
     - yes
     - Run name.
   * - ``out_dir``
     - no
     - Default ``runs/<slug>/pkls``.
   * - ``paper_text_pkl``
     - no
     - Paper-text pickle. Default is the sibling of ``data_file``.
   * - ``force``
     - no
     - Rerun even when the composition pickle exists.

Requires ``model_gnn1_discomat_1.bin``, ``model_gnn2_discomat_0.bin``, and a CUDA build of DGL. Returns ``composition_pkl``.

``extract_property``
--------------------

Run the property GNN on the same infer-table pickle and write ``property_<slug>.pkl``.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``data_file``
     - yes
     - ``infer_table_data`` pickle.
   * - ``slug``
     - yes
     - Run name.
   * - ``out_dir``
     - no
     - Default ``runs/<slug>/pkls``.
   * - ``force``
     - no
     - Rerun even when the property pickle exists.

The weight file is ``best_model_2.bin`` if present, otherwise ``pegamat_2.bin``.

``build_database``
------------------

Join the composition and property pickles into the composition–property CSV.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``composition_pkl``
     - yes
     - Output of ``extract_composition``.
   * - ``property_pkl``
     - yes
     - Output of ``extract_property``.
   * - ``slug``
     - yes
     - Run name.
   * - ``journal_name``
     - no
     - Value stored in ``Journal_Name``. Default is ``slug``.
   * - ``output_csv``
     - no
     - Default ``runs/<slug>/<slug>_composition_property.csv``.

Returns ``csv_path`` and ``n_rows``. A row is one composition linked to one property. One table cell can produce several rows.
