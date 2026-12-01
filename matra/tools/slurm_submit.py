"""Submit large download + GNN extraction jobs to SLURM (Rockfish)."""

from __future__ import annotations

import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from ..config import REPO_DIR, get_config, load_default_issns, slugify, yearly_chunks, default_date_range
from ..registry import tool

SBATCH = os.environ.get("MATRA_SBATCH", "/cm/shared/apps/slurm/current/bin/sbatch")
SQUEUE = os.environ.get("MATRA_SQUEUE", "/cm/shared/apps/slurm/current/bin/squeue")

# Crossref tasks above this count are better as a batch GPU job than an interactive MCP call.
LARGE_TASK_THRESHOLD = 40


def estimate_search_tasks(
    keywords: List[str],
    start_date: Optional[str],
    end_date: Optional[str],
    journal_issns: Optional[List[str]],
) -> dict:
    issns = journal_issns or load_default_issns()
    if not start_date or not end_date:
        start_date, end_date = default_date_range(5)
    chunks = yearly_chunks(start_date, end_date)
    n_kw = max(len(keywords), 1)
    n_tasks = n_kw * len(issns) * len(chunks)
    return {
        "n_keywords": n_kw,
        "n_journals": len(issns),
        "n_year_chunks": len(chunks),
        "n_crossref_tasks": n_tasks,
        "recommend_slurm": n_tasks >= LARGE_TASK_THRESHOLD,
        "start_date": start_date,
        "end_date": end_date,
    }


def _job_script(
    *,
    slug: str,
    query: str,
    keywords: List[str],
    start_date: str,
    end_date: str,
    journals: Optional[List[str]],
    skip_search: bool,
    query_id: Optional[int],
    force_search: bool,
    partition: str,
    time: str,
    account: str,
    gpus: int,
    cpus: int,
    exclude: str,
    nodelist: str,
) -> str:
    cfg = get_config()
    extract_py = cfg.extract_python or "/scratch4/mshiel10/mzaki4/envs/matskraft/bin/python"
    kw = ",".join(keywords)
    issn_arg = f"--journals {','.join(journals)}" if journals else ""
    keys_file = REPO_DIR / "keys.txt"
    keys_export = f'export ELSEVIER_KEYS_FILE="{keys_file}"' if keys_file.is_file() else ""
    email = cfg.email or os.getenv("CROSSREF_EMAIL", "")
    email_arg = f'--email "{email}"' if email else ""
    # --nodelist pins the job; do not also exclude that node.
    exclude_line = f"#SBATCH --exclude={exclude}" if exclude and not nodelist else ""
    nodelist_line = f"#SBATCH --nodelist={nodelist}" if nodelist else ""
    if skip_search and query_id is not None:
        run_cmd = f'''"{extract_py}" -m matra download --query-id {int(query_id)} --slug "{slug}"
"{extract_py}" -m matra extract --slug "{slug}"
'''
    elif skip_search:
        run_cmd = f'''"{extract_py}" -m matra extract --slug "{slug}"
'''
    else:
        force_arg = "--force-search" if force_search else ""
        run_cmd = f'''"{extract_py}" -m matra run {email_arg} --query "{query}" --keywords "{kw}" --start-date {start_date} --end-date {end_date} {issn_arg} --slug "{slug}" {force_arg}
'''

    return f"""#!/bin/bash
#SBATCH --job-name=matra_{slug[:20]}
#SBATCH --time={time}
#SBATCH --partition={partition}
#SBATCH --nodes=1
#SBATCH --gres=gpu:{gpus}
#SBATCH --cpus-per-task={cpus}
#SBATCH --account={account}
{nodelist_line}
{exclude_line}
#SBATCH --output={cfg.data_dir}/slurm/%x.%j.out
#SBATCH --error={cfg.data_dir}/slurm/%x.%j.err

set -euo pipefail
cd "{REPO_DIR}"
source /data/apps/helpers/Lmod || true
module load anaconda || true

# SLURM binds the allocated GPU; do not force device 0 (that can hide the assignment).
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${{CUDA_VISIBLE_DEVICES:-0}}"
export MATRA_CUDA_DEVICE="${{CUDA_VISIBLE_DEVICES%%,*}}"
export MATRA_DATA_DIR="{cfg.data_dir}"
export MATRA_MODELS_DIR="{cfg.models_dir}"
export MATRA_EXTRACT_PYTHON="{extract_py}"
export MATRA_CACHE_DIR="{cfg.cache_dir}"
export MATRA_MATSCIBERT="{cfg.matscibert_dir()}"
export TRANSFORMERS_OFFLINE=1
export CROSSREF_EMAIL="{email}"
export N_WORKERS_SEARCH="1"
export CROSSREF_DELAY="{os.getenv("CROSSREF_DELAY", "2")}"
{keys_export}

echo "host=$(hostname) date=$(date) cuda=$CUDA_VISIBLE_DEVICES job=$SLURM_JOB_ID"
nvidia-smi -L || true
"{extract_py}" -c "import sys, torch; ok=torch.cuda.is_available(); print('cuda', ok, torch.cuda.get_device_name(0) if ok else None); sys.exit(0 if ok else 1)"

{run_cmd}
echo "done $(date)"
"""


@tool(
    name="estimate_job_size",
    description="Estimate Crossref search size (keywords x journals x year chunks). Recommend a SLURM job when the task count is large.",
    parameters={
        "type": "object",
        "properties": {
            "keywords": {"type": "array", "items": {"type": "string"}},
            "start_date": {"type": "string"},
            "end_date": {"type": "string"},
            "journal_issns": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["keywords"],
    },
)
def estimate_job_size(
    keywords: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    journal_issns: Optional[List[str]] = None,
) -> dict:
    est = estimate_search_tasks(keywords, start_date, end_date, journal_issns)
    est["success"] = True
    est["error"] = None
    est["hint"] = (
        "Call submit_slurm_job for download + GNN extraction on a GPU node."
        if est["recommend_slurm"]
        else "Small enough to run interactively with run_pipeline."
    )
    return est


@tool(
    name="submit_slurm_job",
    description="Submit a Rockfish SLURM GPU job that downloads papers and runs MatSKRAFT GNN extraction. Use when many keywords, journals, or years would make an interactive MCP run too slow.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "keywords": {"type": "array", "items": {"type": "string"}},
            "start_date": {"type": "string"},
            "end_date": {"type": "string"},
            "journal_issns": {"type": "array", "items": {"type": "string"}},
            "slug": {"type": "string"},
            "query_id": {"type": "integer", "description": "If search already finished, skip Crossref and only download+extract"},
            "skip_search": {"type": "boolean"},
            "force_search": {"type": "boolean", "description": "Re-run Crossref even if this query is already cached"},
            "partition": {"type": "string", "description": "SLURM partition, default a100"},
            "time": {"type": "string", "description": "Walltime, default 0-12:00"},
            "account": {"type": "string", "description": "SLURM account, default mshiel10_gpu"},
            "gpus": {"type": "integer"},
            "cpus": {"type": "integer"},
            "exclude": {"type": "string", "description": "Comma-separated nodes to skip (default icgpu04; that node currently has a failed GPU)"},
            "nodelist": {"type": "string", "description": "Pin the job to a specific node from scan_gpu_nodes.sh, e.g. gpu03"},
        },
        "required": ["query", "keywords"],
    },
)
def submit_slurm_job(
    query: str,
    keywords: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    journal_issns: Optional[List[str]] = None,
    slug: Optional[str] = None,
    query_id: Optional[int] = None,
    skip_search: bool = False,
    force_search: bool = False,
    partition: Optional[str] = None,
    time: Optional[str] = None,
    account: Optional[str] = None,
    gpus: int = 1,
    cpus: int = 8,
    exclude: Optional[str] = None,
    nodelist: Optional[str] = None,
) -> dict:
    cfg = get_config()
    if not (cfg.email or os.getenv("CROSSREF_EMAIL", "").strip()):
        return {
            "success": False,
            "error": "CROSSREF_EMAIL is required. Pass --email you@jhu.edu or export CROSSREF_EMAIL before submit.",
            "job_id": None,
        }
    if not start_date or not end_date:
        start_date, end_date = default_date_range(5)
    slug = slug or slugify(query)
    est = estimate_search_tasks(keywords, start_date, end_date, journal_issns)
    jobs_dir = cfg.data_dir / "slurm"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    script_path = jobs_dir / f"{slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.sbatch"
    body = _job_script(
        slug=slug,
        query=query,
        keywords=keywords,
        start_date=start_date,
        end_date=end_date,
        journals=journal_issns,
        skip_search=skip_search or query_id is not None,
        query_id=query_id,
        force_search=force_search,
        partition=partition or os.getenv("MATRA_SLURM_PARTITION", "a100"),
        time=time or os.getenv("MATRA_SLURM_TIME", "0-12:00"),
        account=account or os.getenv("MATRA_SLURM_ACCOUNT", "mshiel10_gpu"),
        gpus=gpus,
        cpus=cpus,
        exclude=exclude if exclude is not None else os.getenv("MATRA_SLURM_EXCLUDE", "icgpu04"),
        nodelist=nodelist or "",
    )
    script_path.write_text(body, encoding="utf-8")
    os.chmod(script_path, 0o755)

    sbatch = SBATCH if Path(SBATCH).is_file() else (shutil.which("sbatch") or SBATCH)
    if not Path(sbatch).is_file() and shutil.which("sbatch"):
        sbatch = shutil.which("sbatch")
    if not Path(sbatch).is_file():
        return {
            "success": False,
            "error": f"sbatch not found at {sbatch}. On Rockfish login nodes, module load slurm.",
            "script_path": str(script_path),
            "estimate": est,
        }

    env = os.environ.copy()
    env.setdefault("CROSSREF_EMAIL", cfg.email)
    proc = subprocess.run([sbatch, str(script_path)], capture_output=True, text=True, env=env)
    out = (proc.stdout or "") + (proc.stderr or "")
    job_id = None
    for token in out.replace("\n", " ").split():
        if token.isdigit():
            job_id = token
    if proc.returncode != 0:
        return {
            "success": False,
            "error": out.strip() or f"sbatch exited {proc.returncode}",
            "script_path": str(script_path),
            "estimate": est,
        }
    return {
        "success": True,
        "job_id": job_id,
        "sbatch_output": out.strip(),
        "script_path": str(script_path),
        "log_dir": str(jobs_dir),
        "estimate": est,
        "error": None,
    }


def _sbatch_bin() -> str:
    sbatch = SBATCH if Path(SBATCH).is_file() else (shutil.which("sbatch") or SBATCH)
    if not Path(sbatch).is_file() and shutil.which("sbatch"):
        sbatch = shutil.which("sbatch")
    return sbatch


def _submit_script(script_path: Path) -> dict:
    sbatch = _sbatch_bin()
    if not Path(sbatch).is_file():
        return {
            "success": False,
            "error": f"sbatch not found at {sbatch}. On Rockfish login nodes, module load slurm.",
            "script_path": str(script_path),
            "job_id": None,
        }
    proc = subprocess.run([sbatch, str(script_path)], capture_output=True, text=True, env=os.environ.copy())
    out = (proc.stdout or "") + (proc.stderr or "")
    job_id = None
    for token in out.replace("\n", " ").split():
        if token.isdigit():
            job_id = token
    if proc.returncode != 0:
        return {
            "success": False,
            "error": out.strip() or f"sbatch exited {proc.returncode}",
            "script_path": str(script_path),
            "job_id": None,
        }
    return {
        "success": True,
        "job_id": job_id,
        "sbatch_output": out.strip(),
        "script_path": str(script_path),
        "error": None,
    }


def _ner_job_script(
    *,
    slug: str,
    limit: Optional[int],
    batch_size: int,
    model_dir: Optional[str],
    force: bool,
    partition: str,
    time: str,
    account: str,
    gpus: int,
    cpus: int,
    exclude: str,
    nodelist: str,
) -> str:
    cfg = get_config()
    extract_py = cfg.extract_python or "/scratch4/mshiel10/mzaki4/envs/matskraft/bin/python"
    exclude_line = f"#SBATCH --exclude={exclude}" if exclude and not nodelist else ""
    nodelist_line = f"#SBATCH --nodelist={nodelist}" if nodelist else ""
    model_arg = f'--model-dir "{model_dir}"' if model_dir else ""
    limit_arg = f"--limit {int(limit)}" if limit else ""
    force_arg = "--force" if force else ""
    ner_default = "/home/mzaki4/scr16_mshiel10/mzaki4/mzaki4/zenodo/MatSciBERT/ner/models/matscholar"
    return f"""#!/bin/bash
#SBATCH --job-name=matra_ner_{slug[:16]}
#SBATCH --time={time}
#SBATCH --partition={partition}
#SBATCH --nodes=1
#SBATCH --gres=gpu:{gpus}
#SBATCH --cpus-per-task={cpus}
#SBATCH --account={account}
{nodelist_line}
{exclude_line}
#SBATCH --output={cfg.data_dir}/slurm/%x.%j.out
#SBATCH --error={cfg.data_dir}/slurm/%x.%j.err

set -euo pipefail
cd "{REPO_DIR}"
source /data/apps/helpers/Lmod || true
module load anaconda || true

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${{CUDA_VISIBLE_DEVICES:-0}}"
export MATRA_CUDA_DEVICE="${{CUDA_VISIBLE_DEVICES%%,*}}"
export MATRA_DATA_DIR="{cfg.data_dir}"
export MATRA_MODELS_DIR="{cfg.models_dir}"
export MATRA_EXTRACT_PYTHON="{extract_py}"
export MATRA_CACHE_DIR="{cfg.cache_dir}"
export MATRA_MATSCIBERT="{cfg.matscibert_dir()}"
export MATRA_NER_MODEL="${{MATRA_NER_MODEL:-{ner_default}}}"
export TRANSFORMERS_OFFLINE=1

echo "host=$(hostname) date=$(date) cuda=$CUDA_VISIBLE_DEVICES job=$SLURM_JOB_ID"
nvidia-smi -L || true
"{extract_py}" -c "import sys, torch; ok=torch.cuda.is_available(); print('cuda', ok, torch.cuda.get_device_name(0) if ok else None); sys.exit(0 if ok else 1)"

"{extract_py}" -m matra abstract-ner --slug "{slug}" --batch-size {int(batch_size)} {limit_arg} {model_arg} {force_arg}
echo "done $(date)"
"""


@tool(
    name="submit_abstract_ner_job",
    description=(
        "Submit a Rockfish SLURM GPU job that runs MatSciBERT NER on abstracts for a run slug. "
        "Use limit for a small test (e.g. 100 papers). Writes {slug}_abstract_ner.csv and .sqlite keyed by PII."
    ),
    parameters={
        "type": "object",
        "properties": {
            "slug": {"type": "string"},
            "limit": {"type": "integer", "description": "Only the first N papers (omit for the full corpus)"},
            "batch_size": {"type": "integer"},
            "model_dir": {"type": "string"},
            "force": {"type": "boolean"},
            "partition": {"type": "string"},
            "time": {"type": "string", "description": "Walltime, default 0-02:00"},
            "account": {"type": "string"},
            "gpus": {"type": "integer"},
            "cpus": {"type": "integer"},
            "exclude": {"type": "string"},
            "nodelist": {"type": "string"},
        },
        "required": ["slug"],
    },
)
def submit_abstract_ner_job(
    slug: str,
    limit: Optional[int] = None,
    batch_size: int = 16,
    model_dir: Optional[str] = None,
    force: bool = False,
    partition: Optional[str] = None,
    time: Optional[str] = None,
    account: Optional[str] = None,
    gpus: int = 1,
    cpus: int = 4,
    exclude: Optional[str] = None,
    nodelist: Optional[str] = None,
) -> dict:
    cfg = get_config()
    jobs_dir = cfg.data_dir / "slurm"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    script_path = jobs_dir / f"ner_{slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.sbatch"
    body = _ner_job_script(
        slug=slug,
        limit=limit,
        batch_size=batch_size or 16,
        model_dir=model_dir,
        force=force,
        partition=partition or os.getenv("MATRA_SLURM_PARTITION", "a100"),
        time=time or os.getenv("MATRA_SLURM_NER_TIME", "0-02:00"),
        account=account or os.getenv("MATRA_SLURM_ACCOUNT", "mshiel10_gpu"),
        gpus=gpus,
        cpus=cpus,
        exclude=exclude if exclude is not None else os.getenv("MATRA_SLURM_EXCLUDE", "icgpu04"),
        nodelist=nodelist or "",
    )
    script_path.write_text(body, encoding="utf-8")
    os.chmod(script_path, 0o755)
    result = _submit_script(script_path)
    result["log_dir"] = str(jobs_dir)
    result["slug"] = slug
    result["limit"] = limit
    return result
