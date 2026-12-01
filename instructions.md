# Publishing MatRA and using it from an agent

Repository: https://github.com/zakidotai/matra.git

MatRA is a materials-research agent. An MCP client (Cursor, or any other client that speaks MCP) calls tools for Crossref search, Elsevier XML download, MatSKRAFT composition and property extraction, and a composition–property CSV.

Search and download run in a normal Python 3.10+ environment. Composition and property extraction run in a separate GPU environment.

## What to push

Push the source that another person needs to install the tools. Do not push secrets, downloaded papers, run outputs, or model weights.

Push:

- `matra/` — the package, CLI, MCP server, and tools
- `matra/data/journals.json` — default journal ISSNs
- `pyproject.toml`
- `README.md` and this file
- `examples/mcp.json` — MCP config with placeholders, not a filled-in local config
- `MatSKRAFT/` — extraction code (Python and small data files only)
- `scripts/` — `install_extract_env.sh`, `fetch_models.sh`, and the other helper scripts
- `models/README.md` — the list of weight files to place locally

Do not push:

- `keys.txt`, any `*keys.txt`, or `.env` — Elsevier API keys
- `.cursor/mcp.json` once it contains this machine’s paths, email, or key file
- `matra_data/` — master database, downloaded XML, pickles, CSVs, and SLURM logs
- Downloaded corpora and tables (`end_to_end/corpus_*`, `combined_xmls/`, `*.xml`, `*.pkl`)
- Model weights: `models/*.bin`, `models/*.pkl`, and `models/matscibert/pytorch_model.bin`
- Virtual environments, `__pycache__/`, and `*.egg-info/`

`.gitignore` already excludes `*keys.txt`, `matra_data/`, and `*.bin`. Tokenizer files under `models/matscibert/` (`config.json`, `vocab.txt`) are small but useless without the weights, so leave that directory out of the commit as well.

Before the first push of the tool package, review `git status` and confirm none of the paths above are staged. A safe add is:

```bash
git add matra pyproject.toml README.md instructions.md examples MatSKRAFT scripts models/README.md
git status
git commit -m "Publish MatRA tools and agent setup instructions"
git push origin HEAD
```

## What a collaborator installs locally

These files are required to run extraction, and each person obtains them themselves:

| Local file | Role |
|---|---|
| `keys.txt` or `ELSEVIER_API_KEYS` | Elsevier full-text API keys, one key per line in the file |
| `models/model_gnn1_discomat_1.bin` | Composition GNN 1 |
| `models/model_gnn2_discomat_0.bin` | Composition GNN 2 |
| `models/pegamat_2.bin` | Property GNN |
| `models/pi_predictor.pkl` | Composition post-processing |
| `models/matscibert/` | MatSciBERT (`config.json`, `vocab.txt`, `tokenizer_config.json`, `special_tokens_map.json`, `pytorch_model.bin`) |

MatSciBERT is https://huggingface.co/m3rg-iitd/matscibert. The table step loads it with `local_files_only=True`, so the files have to be on disk. The extraction environment uses Transformers 4.6, which cannot download that repo from today’s Hub API; download the files with `curl` or a current `huggingface_hub` into `models/matscibert/`.

GNN weights are not in this git repo. Copy them into `models/` from the existing DiSCoMaT / MatSKRAFT checkpoint directory (`scripts/fetch_models.sh` looks at `DISCOMAT_MODELS` and `inference/DiSCoMaT/code/inference/models`).

## Clone and install

The agent process needs Python 3.10 or newer because the `mcp` package is not installed on 3.9.

```bash
git clone https://github.com/zakidotai/matra.git
cd matra
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
```

`pip install -e .` puts `matra` on that interpreter’s path, so `python -m matra mcp` works no matter which directory the agent starts in.

Create `keys.txt` in the repo root (one Elsevier key per line) or export keys in the environment:

```bash
export CROSSREF_EMAIL=you@example.com
export ELSEVIER_API_KEYS=key1,key2
# alternative to ELSEVIER_API_KEYS:
# export ELSEVIER_KEYS_FILE=/absolute/path/to/keys.txt
export MATRA_DATA_DIR=/absolute/path/to/matra_data
```

`MATRA_DATA_DIR` is where the SQLite master database and per-run folders are written. It stays outside git.

Check the tool list:

```bash
python -m matra tools
```

## GPU environment for extraction

Search and download do not need a GPU. `extract_composition` and `extract_property` do. They run as a subprocess of `MATRA_EXTRACT_PYTHON`, which must be a different environment from the agent:

- Python 3.9
- PyTorch 2.2.1 with CUDA 12.1 (`torch==2.2.1+cu121`)
- DGL **2.1.0+cu121**, not the PyPI wheel

The PyPI wheel `dgl==2.1.0` is CPU-only. On a GPU node it fails with `Device API cuda is not enabled`. Install the CUDA build instead, for example the conda package `dgl-2.1.0.cu121` from the channel `dglteam/label/cu121` (https://conda.anaconda.org/dglteam/label/cu121/linux-64/dgl-2.1.0.cu121-py39_0.tar.bz2). `MatSKRAFT/install_requirements.sh` creates the Python 3.9 env and installs PyTorch; after it finishes, replace DGL with the CUDA build.

```bash
export MATRA_EXTRACT_PYTHON=/absolute/path/to/envs/matra/bin/python
export MATRA_MODELS_DIR=/absolute/path/to/matra/models
export MATRA_MATSCIBERT=/absolute/path/to/matra/models/matscibert
export MATRA_CUDA_DEVICE=0
```

On a login node with no GPU, submit extraction with `python -m matra submit`. Set `MATRA_SLURM_PARTITION`, `MATRA_SLURM_ACCOUNT`, and `MATRA_SLURM_TIME` for the cluster. The code defaults (`a100`, `mshiel10_gpu`) are specific to one allocation and will be rejected elsewhere. On this cluster the working account is `mshiel10` on the `a100` partition.

## Use it in Cursor

Copy `examples/mcp.json` to the project file `.cursor/mcp.json`, or to the user file `~/.cursor/mcp.json`. Point `command` at the Python 3.10+ environment where `pip install -e .` was run. Replace every placeholder with absolute paths.

```json
{
  "mcpServers": {
    "matra": {
      "command": "/absolute/path/to/matra/.venv/bin/python",
      "args": ["-m", "matra", "mcp"],
      "cwd": "/absolute/path/to/matra",
      "env": {
        "CROSSREF_EMAIL": "you@example.com",
        "ELSEVIER_KEYS_FILE": "/absolute/path/to/matra/keys.txt",
        "MATRA_DATA_DIR": "/absolute/path/to/matra_data",
        "MATRA_EXTRACT_PYTHON": "/absolute/path/to/envs/matra/bin/python",
        "MATRA_MODELS_DIR": "/absolute/path/to/matra/models",
        "MATRA_MATSCIBERT": "/absolute/path/to/matra/models/matscibert",
        "MATRA_CUDA_DEVICE": "0",
        "CUDA_VISIBLE_DEVICES": "0"
      }
    }
  }
}
```

Reload MCP servers in Cursor (command palette: **MCP: Reload**). The server should connect and expose the tools below.

Other MCP clients use the same command. Start `python -m matra mcp` over stdio; the client supplies the environment variables above.

## Tools the agent can call

| Tool | What it does |
|---|---|
| `generate_keywords` | Turn a materials question into Crossref phrases. Pass `keywords` to skip an LLM. |
| `crossref_search` | Search by keyword, `YYYY-MM` or `YYYY-MM-DD` range, and ISSN. Ceramics International is `0272-8842`. |
| `plan_downloads` | Split a query into papers already on disk and papers still needed. |
| `download_articles` | Download Elsevier full-text XML for one `query_id`. |
| `prepare_corpus` | Copy downloaded XML into `combined_xmls/{pii}/`. |
| `prepare_tables` | Parse tables and tokenize them with MatSciBERT. |
| `extract_composition` | Run composition GNN 1, GNN 2, and merge. Needs the GPU environment. |
| `extract_property` | Run the property GNN. Needs the GPU environment. |
| `build_database` | Write the composition–property CSV. |
| `run_pipeline` | Run the steps above in order. |
| `extract_from_slug` | Extract from an already downloaded run folder. |
| `submit_slurm_job` | Run download and extraction on a GPU node. |
| `estimate_job_size` | Estimate how many Crossref calls a query will make. |
| `extract_paper_keywords` | Read author keywords from downloaded XML. |
| `extract_abstract_ner` | MatSciBERT NER on abstracts. |
| `plot_ner_graph` | Co-occurrence graph from abstract NER. |
| `classify_matscibert_relations` | Relation labels between entities in a paragraph. |
| `plot_periodic_table` | Element counts from a composition–property CSV. |

CSV columns: `Article PII`, `Table No.`, `ID`, `Proxy_ID`, `Composition`, `Property`, `Journal_Name`.

A worked run is oxide-glass papers in Ceramics International for November 2026:

```text
crossref_search
  query: oxide glass papers in Ceramics International from November 2026
  keywords: ["oxide glass", "oxide glasses"]
  start_date: 2026-11-01
  end_date: 2026-11-30
  journal_issns: ["0272-8842"]
  slug: oxide_glass_ceramics_international_2026_11
download_articles with the returned query_id
extract_from_slug with that slug
```

The CSV is written under `MATRA_DATA_DIR/runs/<slug>/`.
