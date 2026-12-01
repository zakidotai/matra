"""Elsevier XML download with skip-if-already-downloaded."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import List, Optional

import requests
from bs4 import BeautifulSoup
from joblib import Parallel, delayed

from .. import db
from ..config import get_config
from ..progress import pbar
from ..registry import tool

logger = logging.getLogger(__name__)


def _journal_dir(name: str) -> str:
    return "_".join(str(name or "Unknown").replace("&amp;", "and").split())


def _already_have(doi: str, corpus_dir: Path) -> Optional[str]:
    row = db.paper_status(doi)
    if row and row.get("status") == "downloaded" and row.get("xml_path") and os.path.exists(row["xml_path"]):
        return row["xml_path"]
    return None


def download_one(doi: str, journal: str, output_base: str, api_keys: List[str], api_base: str) -> dict:
    existing = _already_have(doi, Path(output_base))
    if existing:
        return {"success": True, "doi": doi, "skipped": True, "xml_path": existing, "pii": None, "error": None}

    jdir = os.path.join(output_base, _journal_dir(journal))
    os.makedirs(jdir, exist_ok=True)
    key = random.choice(api_keys)
    url = f"{api_base}{doi}?APIKey={key}"
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.content, "xml")
        pii_el = soup.find("xocs:pii-unformatted")
        if pii_el is None:
            db.mark_paper(doi, "failed", error="PII not found")
            return {"success": False, "doi": doi, "skipped": False, "xml_path": None, "pii": None, "error": "PII not found"}
        pii = pii_el.text
        pii_path = os.path.join(jdir, str(pii))
        xml_path = os.path.join(pii_path, f"{pii}.xml")
        os.makedirs(pii_path, exist_ok=True)
        with open(xml_path, "w", encoding="utf-8") as f:
            f.write(str(soup))
        db.mark_paper(doi, "downloaded", pii=pii, xml_path=xml_path)
        return {"success": True, "doi": doi, "skipped": False, "xml_path": xml_path, "pii": pii, "error": None}
    except Exception as exc:
        db.mark_paper(doi, "failed", error=str(exc))
        return {"success": False, "doi": doi, "skipped": False, "xml_path": None, "pii": None, "error": str(exc)}


@tool(
    name="plan_downloads",
    description="Split a query's DOIs into already downloaded vs still needed.",
    parameters={
        "type": "object",
        "properties": {
            "query_id": {"type": "integer", "description": "Query id from crossref_search"},
        },
        "required": ["query_id"],
    },
)
def plan_downloads(query_id: int) -> dict:
    rows = db.dois_for_query(query_id)
    already, needed = [], []
    for row in rows:
        path = row.get("xml_path")
        if row.get("status") == "downloaded" and path and os.path.exists(path):
            already.append(row)
        else:
            needed.append(row)
    return {
        "success": True,
        "already_downloaded": len(already),
        "to_download": len(needed),
        "needed_dois": [r["doi"] for r in needed],
        "error": None,
    }


@tool(
    name="download_articles",
    description="Download Elsevier full-text XML for DOIs that are not already on disk. Updates the master database.",
    parameters={
        "type": "object",
        "properties": {
            "query_id": {"type": "integer", "description": "Query id from crossref_search"},
            "slug": {"type": "string", "description": "Run folder name"},
            "n_workers": {"type": "integer", "description": "Parallel download workers"},
        },
        "required": ["query_id"],
    },
)
def download_articles(query_id: int, slug: Optional[str] = None, n_workers: Optional[int] = None) -> dict:
    cfg = get_config()
    if not cfg.api_keys:
        return {"success": False, "error": "No Elsevier API keys (ELSEVIER_API_KEYS or keys.txt)", "successful": 0}

    rows = db.dois_for_query(query_id)
    if not rows:
        return {"success": False, "error": "No DOIs for this query", "successful": 0}

    if slug is None:
        import sqlite3
        from ..config import get_config as _gc
        with sqlite3.connect(str(_gc().db_path)) as conn:
            slug = conn.execute("SELECT slug FROM queries WHERE id=?", (query_id,)).fetchone()[0]

    corpus_dir = cfg.query_dir(slug) / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    workers = n_workers or cfg.n_workers_download

    plan = plan_downloads(query_id)
    todo = {d.lower() for d in plan["needed_dois"]}
    tasks = [(r["doi"], r.get("journal") or "Unknown", str(corpus_dir), cfg.api_keys, cfg.elsevier_api_base) for r in rows if r["doi"].lower() in todo]

    logger.info("Downloading %s new articles (%s already present)", len(tasks), plan["already_downloaded"])
    results = Parallel(n_jobs=workers)(delayed(download_one)(*t) for t in pbar(tasks, desc="Download")) if tasks else []

    ok = sum(1 for r in results if r["success"])
    skipped = plan["already_downloaded"]
    failed = sum(1 for r in results if not r["success"])
    return {
        "success": True,
        "corpus_dir": str(corpus_dir),
        "successful": ok,
        "skipped": skipped,
        "failed": failed,
        "error": None,
    }
