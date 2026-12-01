Installation
============

MatRA uses two Python environments.

* The **agent environment** (Python 3.10 or newer) runs search, download, and the MCP server.
* The **extraction environment** (Python 3.9, CUDA) runs the composition and property models.

Search and download do not need a GPU. Composition and property extraction do.

Clone
-----

.. code-block:: bash

   git clone https://github.com/zakidotai/matra.git
   cd matra

The git clone does not include Elsevier API keys, downloaded papers, or model weights. See :doc:`configuration` for the files you add locally.

Agent environment
-----------------

The ``mcp`` package is required for the agent server and is only installed on Python 3.10 and newer.

.. code-block:: bash

   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -e .

An editable install puts ``matra`` on that interpreter, so ``python -m matra`` works even when the process is not started inside the repository.

Extraction environment
----------------------

``MATRA_EXTRACT_PYTHON`` must point at a separate interpreter with:

* Python 3.9
* PyTorch 2.2.1 built for CUDA 12.1 (``torch==2.2.1+cu121``)
* DGL 2.1.0 built for CUDA 12.1 (``dgl==2.1.0+cu121``)
* Transformers 4.6 and the rest of the MatSKRAFT stack

``MatSKRAFT/install_requirements.sh`` creates the Python 3.9 environment and installs PyTorch. The DGL wheel on PyPI is CPU-only. On a GPU it fails with ``Device API cuda is not enabled``. After the script finishes, install the CUDA build instead. The matching conda package is ``dgl-2.1.0.cu121`` from the ``dglteam/label/cu121`` channel.

Model files
-----------

Place these under ``models/`` (or set ``MATRA_MODELS_DIR``):

* ``model_gnn1_discomat_1.bin``
* ``model_gnn2_discomat_0.bin``
* ``pegamat_2.bin``
* ``pi_predictor.pkl``

``scripts/fetch_models.sh`` copies them from a local DiSCoMaT checkpoint directory when ``DISCOMAT_MODELS`` or ``inference/DiSCoMaT/code/inference/models`` contains the files.

MatSciBERT (https://huggingface.co/m3rg-iitd/matscibert) must sit in a directory that contains ``config.json``, ``vocab.txt``, ``tokenizer_config.json``, ``special_tokens_map.json``, and ``pytorch_model.bin``. Table preparation loads it with ``local_files_only=True``. Transformers 4.6 cannot download that repository from the current Hugging Face API, so download the files with ``curl`` or a current ``huggingface_hub`` and point ``MATRA_MATSCIBERT`` at the directory.

Check the install
-----------------

.. code-block:: bash

   python -m matra tools
