Quick start
===========

This example searches Ceramics International for oxide-glass papers published in November 2026, downloads the full text, and writes a composition–property CSV.

Ceramics International has ISSN ``0272-8842``. Dates may be ``YYYY-MM`` or ``YYYY-MM-DD``.

From the command line
---------------------

.. code-block:: bash

   export CROSSREF_EMAIL=you@example.com
   export ELSEVIER_KEYS_FILE=/absolute/path/to/keys.txt
   export MATRA_DATA_DIR=/absolute/path/to/matra_data
   export MATRA_EXTRACT_PYTHON=/absolute/path/to/envs/matra/bin/python

   python -m matra run \
     --query "oxide glass papers in Ceramics International from November 2026" \
     --keywords "oxide glass,oxide glasses" \
     --start-date 2026-11-01 \
     --end-date 2026-11-30 \
     --journals 0272-8842 \
     --slug oxide_glass_ceramics_international_2026_11

On a machine without a GPU, stop after download and submit extraction to a GPU node:

.. code-block:: bash

   python -m matra run \
     --query "oxide glass papers in Ceramics International from November 2026" \
     --keywords "oxide glass,oxide glasses" \
     --start-date 2026-11-01 \
     --end-date 2026-11-30 \
     --journals 0272-8842 \
     --slug oxide_glass_ceramics_international_2026_11 \
     --skip-extract

   python -m matra submit \
     --query "oxide glass papers in Ceramics International from November 2026" \
     --keywords "oxide glass,oxide glasses" \
     --start-date 2026-11-01 \
     --end-date 2026-11-30 \
     --journals 0272-8842 \
     --slug oxide_glass_ceramics_international_2026_11 \
     --skip-search \
     --account "$MATRA_SLURM_ACCOUNT" \
     --partition "$MATRA_SLURM_PARTITION"

``--skip-search`` with no ``--query-id`` runs extraction only, for a corpus that is already on disk.

From an agent
-------------

Call the tools in this order:

1. ``crossref_search`` with the query, keywords, dates, journal ISSN, and slug.
2. ``download_articles`` with the returned ``query_id``.
3. ``extract_from_slug`` with the same slug, or ``submit_slurm_job`` with ``skip_search`` true when the agent host has no GPU.

The CSV is ``$MATRA_DATA_DIR/runs/<slug>/<slug>_composition_property.csv``.
