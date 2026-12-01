"""Shared subprocess helper for MatSKRAFT GNN scripts."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

from .config import REPO_DIR, get_config

logger = logging.getLogger(__name__)


def extract_python() -> str:
    cfg = get_config()
    return cfg.extract_python or sys.executable


def _copy_if_needed(src: Path, dest: Path) -> None:
    if dest.exists() or not src.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def ensure_inference_sidecars(table_dir: Path) -> None:
    """Create the default-named pickles GNN1/GNN2/property load at import time.

    prepare_tables writes slug-suffixed names (extracted_regex_{slug}.pkl).
    The MatSKRAFT scripts still open extracted_regex.pkl, inference_paper_text_test.pkl,
    and ../../models/pi_predictor.pkl.
    """
    cfg = get_config()
    table_dir = Path(table_dir).resolve()
    table_dir.mkdir(parents=True, exist_ok=True)

    regex_dest = table_dir / "extracted_regex.pkl"
    if not regex_dest.exists():
        cands = sorted(p for p in table_dir.glob("extracted_regex_*.pkl"))
        if cands:
            _copy_if_needed(cands[0], regex_dest)

    text_dest = table_dir / "inference_paper_text_test.pkl"
    if not text_dest.exists():
        skip = {"inference_paper_text_test.pkl", "inference_paper_text.pkl"}
        cands = sorted(p for p in table_dir.glob("inference_paper_text_*.pkl") if p.name not in skip)
        if cands:
            _copy_if_needed(cands[0], text_dest)
        else:
            _copy_if_needed(table_dir / "inference_paper_text.pkl", text_dest)

    src_ec = cfg.matskraft_dir / "Matskraft_composition" / "data" / "elements_compounds.pkl"
    _copy_if_needed(src_ec, table_dir / "elements_compounds.pkl")

    pi_candidates = [
        cfg.models_dir / "pi_predictor.pkl",
        cfg.matskraft_dir / "Matskraft_composition" / "models" / "pi_predictor.pkl",
        REPO_DIR / "inference" / "DiSCoMaT" / "code" / "inference" / "models" / "pi_predictor.pkl",
    ]
    src_pi = next((p for p in pi_candidates if p.is_file()), None)
    if src_pi:
        _copy_if_needed(src_pi, cfg.models_dir / "pi_predictor.pkl")
        _copy_if_needed(src_pi, cfg.matskraft_dir / "Matskraft_composition" / "models" / "pi_predictor.pkl")


def extract_env(table_dir: Path, paper_text_pkl: Optional[Path] = None) -> Dict[str, str]:
    cfg = get_config()
    table_dir = Path(table_dir).resolve()
    ensure_inference_sidecars(table_dir)
    env = os.environ.copy()
    # Keep SLURM's GPU binding if already set; otherwise use MATRA_CUDA_DEVICE.
    env["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES") or cfg.cuda_device
    env["MATRA_CACHE_DIR"] = str(cfg.cache_dir)
    env["MATRA_TABLE_DIR"] = str(table_dir)
    env["MATRA_MODELS_DIR"] = str(cfg.models_dir)
    ms = cfg.matscibert_dir()
    if (ms / "config.json").is_file():
        env["MATRA_MATSCIBERT"] = str(ms)
    env["COMP_DATA_PATH"] = env.get("COMP_DATA_PATH", "")
    text = Path(paper_text_pkl) if paper_text_pkl else table_dir / "inference_paper_text_test.pkl"
    if text.is_file():
        env["MATRA_PAPER_TEXT_PKL"] = str(text)
    regex = table_dir / "extracted_regex.pkl"
    if regex.is_file():
        env["MATRA_REGEX_PKL"] = str(regex)
    pi = cfg.models_dir / "pi_predictor.pkl"
    if pi.is_file():
        env["MATRA_PI_PREDICTOR"] = str(pi)
    return env


def run_script(script: Path, args: List[str], cwd: Path, env: Dict[str, str], log_file: Optional[Path] = None) -> dict:
    cmd = [extract_python(), "-u", str(script), *args]
    logger.info("Running: %s (cwd=%s)", " ".join(cmd), cwd)
    print(f"--- subprocess {script.name} ---", file=sys.stderr, flush=True)
    run_env = dict(env)
    run_env["PYTHONUNBUFFERED"] = "1"
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_file, "w", encoding="utf-8")
    else:
        log_fh = None
    chunks: List[str] = []
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            chunks.append(line)
            sys.stderr.write(line)
            sys.stderr.flush()
            if log_fh:
                log_fh.write(line)
                log_fh.flush()
        rc = proc.wait()
    finally:
        if log_fh:
            log_fh.close()
    if rc != 0:
        tail = "".join(chunks)[-2000:]
        return {"success": False, "error": f"{script.name} failed:\n{tail}"}
    return {"success": True, "error": None}
