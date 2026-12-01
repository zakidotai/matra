Analysis
========

These tools run after a corpus or a composition–property CSV exists. Named-entity and relation models need the extraction environment and their own weight files.

``extract_abstract_ner``
------------------------

Run MatSciBERT Matscholar NER on abstracts from ``corpus.csv``. Abstracts longer than 512 wordpieces are split into windows rather than truncated.

Entity types are ``MAT``, ``PRO``, ``APL``, ``CMT``, ``DSC``, ``SMT``, and ``SPL``.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``slug``
     - yes
     - Run name. Reads ``runs/<slug>/corpus.csv``.
   * - ``corpus_csv``
     - no
     - Override the input CSV.
   * - ``output_csv``
     - no
     - Default ``<slug>_abstract_ner.csv``. A SQLite file with the same stem is written beside it, keyed by PII.
   * - ``limit``
     - no
     - Only the first N papers.
   * - ``batch_size``
     - no
     - Default 16.
   * - ``model_dir``
     - no
     - Directory containing ``pytorch_model.bin``.
   * - ``force``
     - no
     - Overwrite existing outputs.

For a whole corpus, prefer ``submit_abstract_ner_job``.

``plot_ner_graph``
------------------

Build a browser knowledge graph from an abstract-NER CSV. Nodes are entities. An edge connects two entities that occur in the same abstract; its type is the pair of tags (``MAT`` with ``PRO`` becomes ``MAT_PRO``) and its weight is how often that pair appears.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``slug``
     - yes
     - Run name. Default input is ``<slug>_abstract_ner.csv``.
   * - ``ner_csv``
     - no
     - Override the NER CSV.
   * - ``output_html``
     - no
     - Default ``<slug>_ner_graph.html``.
   * - ``max_nodes``
     - no
     - Keep the most frequent N entities. Default 200.
   * - ``min_weight``
     - no
     - Drop edges rarer than this. Default 2.
   * - ``max_edges``
     - no
     - Keep the strongest N edges after that filter. Default 1500.

Also writes a node CSV and an edge CSV next to the HTML.

``classify_matscibert_relations``
---------------------------------

Label relations in materials-science sentences. Matscholar NER finds entities. A relation model then labels each ordered pair inside a sentence. There is no "no relation" class: every scored pair receives one of the synthesis-relation labels. Use ``min_confidence`` to drop weak labels.

Labels include ``Amount_Of``, ``Apparatus_Of``, ``Condition_Of``, ``Descriptor_Of``, ``Next_Operation``, ``Number_Of``, ``Participant_Material``, ``Property_Of``, ``Recipe_Precursor``, ``Recipe_Target``, ``Solvent_Material``, and ``Type_Of``.

A sentence that already contains ``[E1]...[/E1]`` and ``[E2]...[/E2]`` is classified directly. Set ``use_pos`` to choose those spans from part-of-speech chunks when the markers are absent.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``text``
     - no
     - One paragraph or sentence.
   * - ``texts``
     - no
     - Several paragraphs, each classified separately.
   * - ``max_pairs``
     - no
     - Maximum ordered pairs scored per sentence. Default 64. ``0`` means all pairs.
   * - ``min_confidence``
     - no
     - Drop labels below this probability. Default 0.
   * - ``batch_size``
     - no
     - Default 8.
   * - ``include_scores``
     - no
     - Include the probability of every label.
   * - ``ner_model_dir``
     - no
     - Directory containing the NER ``pytorch_model.bin``.
   * - ``rc_model``
     - no
     - Relation-classification weights file or directory.
   * - ``use_pos``
     - no
     - Assign spans from part-of-speech chunks when markers are absent.

Pass ``text`` or ``texts``. Offsets in the result refer to the normalized sentence.

``plot_periodic_table``
-----------------------

Filter a composition–property CSV and plot how often each element appears. By default each distinct composition is counted once. ``row_wise`` counts every CSV row instead, which weights compositions that have many properties.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Argument
     - Required
     - Meaning
   * - ``csv_path``
     - no
     - Composition–property CSV. Required if ``slug`` is omitted.
   * - ``slug``
     - no
     - Find ``<slug>_composition_property.csv`` under ``MATRA_DATA_DIR``.
   * - ``material_class``
     - no
     - Keep compositions that contain the family anion: ``carbide`` (C), ``oxide`` (O), ``nitride`` (N), ``boride`` (B), ``silicide`` (Si), ``hydride`` (H), ``phosphide`` (P), ``sulfide`` (S).
   * - ``property_name``
     - no
     - Case-insensitive substring of the property name, such as ``hardness`` or ``Density``.
   * - ``must_contain``
     - no
     - Element symbols that must all be present.
   * - ``exclude_elements``
     - no
     - Drop compositions that contain any of these symbols.
   * - ``output_dir``
     - no
     - Default ``<csv directory>/periodic_table``.
   * - ``cmap``
     - no
     - Matplotlib colormap. Default ``RdPu``.
   * - ``log_scale``
     - no
     - Logarithmic color scale. Default true.
   * - ``row_wise``
     - no
     - Count every row instead of each distinct composition.

Writes a filtered CSV, a counts CSV, HTML, and PNG.
