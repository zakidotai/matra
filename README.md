# MatRA — materials research agent

Search Elsevier journals, download papers, extract compositions and properties with MatSKRAFT, and write a composition–property CSV.

```
natural language query
    → keywords (yours or an LLM)
    → Crossref (default: last 5 years, 27 materials journals)
    → skip already-downloaded DOIs
    → Elsevier XML
    → GNN composition + property extraction
    → composition-property CSV
```

## Install

```bash
pip install -e .
export CROSSREF_EMAIL=you@example.com
export ELSEVIER_API_KEYS=key1,key2
# or keep keys in keys.txt (gitignored)
```

GPU extraction env lives on scratch (home quota is tight):

```bash
bash scripts/install_extract_env.sh
bash scripts/fetch_models.sh
export MATRA_EXTRACT_PYTHON=/scratch4/mshiel10/mzaki4/envs/matskraft/bin/python
export CUDA_VISIBLE_DEVICES=0
export MATRA_CUDA_DEVICE=0
```

Optional keyword LLM (any OpenAI-compatible server):

```bash
export MATRA_LLM_BASE_URL=http://localhost:8000
export MATRA_LLM_MODEL=llama3-8b-instruct
```

## Run

```bash
# Full pipeline. Pass keywords to skip the LLM.
python -m matra run \
  --query "high oxidation resistance and high strength at high temperatures" \
  --keywords "oxidation resistance,high temperature strength"

# Search + download only
python -m matra run --query "carbide fracture" --keywords "carbide fracture" --skip-extract

# Large search: submit download + GNN extraction to a GPU node
# (do not run GNNs on icgpu04 — that node currently needs a reboot)
python -m matra submit \
  --query "oxidation resistant ceramics" \
  --keywords "oxidation resistant ceramics,high temperature oxidation" \
  --start-date 2020-01 --end-date 2026-09 \
  --partition a100 --time 0-12:00 --account mshiel10_gpu

# Already-downloaded corpus: skip Crossref and only download leftovers + extract
python -m matra submit --query "..." --keywords "..." --query-id 2 --skip-search --slug oxidation_resistant_ceramics_2027_jan


# Register papers you already downloaded
python -m matra seed --csv end_to_end/corpus_carbide_Mo.csv
```

Default dates are the last 5 years. Override with `--start-date 2022-01 --end-date 2024-12`. Default journals are the 27 ISSNs in `matra/data/journals.json`.

A SQLite file `{MATRA_DATA_DIR}/master.db` (default `./matra_data/master.db`) stores queries, DOIs, and download status so the same search or paper is not repeated.

Output CSV columns: `Article PII`, `Table No.`, `ID`, `Proxy_ID`, `Composition`, `Property`, `Journal_Name`.

## MCP (Cursor)

```bash
python -m matra mcp
```

Example Cursor MCP config (`~/.cursor/mcp.json` or project `.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "matra": {
      "command": "python",
      "args": ["-m", "matra", "mcp"],
      "env": {
        "CROSSREF_EMAIL": "you@example.com",
        "ELSEVIER_API_KEYS": "key1,key2",
        "MATRA_DATA_DIR": "/path/to/matra_data",
        "MATRA_CUDA_DEVICE": "0"
      }
    }
  }
}
```

`python -m matra tools` lists every tool. Add a new one by creating `matra/tools/my_tool.py`, decorating the function with `@tool(...)`, and importing it from `matra/tools/__init__.py`.

## Environment

| Variable | Purpose |
|----------|---------|
| `CROSSREF_EMAIL` | Required for Crossref |
| `ELSEVIER_API_KEYS` | Comma-separated Elsevier keys |
| `MATRA_DATA_DIR` | Master DB and run folders |
| `MATRA_MODELS_DIR` | GNN `.bin` weights |
| `MATRA_EXTRACT_PYTHON` | Python with torch/DGL (`/scratch4/mshiel10/mzaki4/envs/matskraft/bin/python`) |
| `MATRA_CUDA_DEVICE` | GPU index (default `0`) |
| `MATRA_SLURM_PARTITION` | Default `a100` |
| `MATRA_SLURM_ACCOUNT` | Default `mshiel10_gpu` |
| `MATRA_LLM_BASE_URL` | Optional OpenAI-compatible endpoint for keywords |

Search and download do not need a GPU. Composition and property extraction do.

If PyTorch reports no GPU while `nvidia-smi` shows A100s, a failed device on the node (here GPU3) often poisons CUDA for the whole process. Unset an empty `CUDA_VISIBLE_DEVICES`, then set `CUDA_VISIBLE_DEVICES=0`. Interactive sessions on `icgpu04` may still fail until that GPU is reset; SLURM jobs on other `a100` nodes are the reliable path.
