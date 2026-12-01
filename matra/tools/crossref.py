"""Crossref search with yearly chunks, default journals, and master-DB reuse."""

from __future__ import annotations

import logging
import time
from typing import List, Optional
from urllib.parse import quote

import pandas as pd
import requests

from ..config import default_date_range, get_config, load_default_issns, yearly_chunks
from .. import db
from ..progress import pbar
from ..registry import tool

logger = logging.getLogger(__name__)


def _crossref_get(url: str, headers: dict, params: dict, delay: float, max_retries: int = 8) -> dict:
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            r = requests.get(url, headers=headers, timeout=100, params=params)
            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After")
                try:
                    wait = float(retry_after)
                except (TypeError, ValueError):
                    wait = delay * (2 ** attempt)
                wait = min(max(wait, delay), 120)
                logger.warning(
                    "Crossref HTTP 429, sleeping %.1fs (attempt %s/%s)",
                    wait,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            last_exc = exc
            wait = delay * (attempt + 1)
            logger.warning("Crossref request failed (%s); retrying in %.1fs", exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Crossref retries exhausted: {last_exc}")


def _search_one(
    query: str,
    start_date: str,
    end_date: str,
    issn: str,
    email: str,
    max_rows: int,
    base_url: str,
    delay: float,
) -> pd.DataFrame:
    rows = []
    cursor = "*"
    headers = {"Accept": "application/json", "mailto": email}
    filters = [f"from-pub-date:{start_date}", f"until-pub-date:{end_date}", f"issn:{issn}"]
    params = {"filter": ",".join(filters)}
    while True:
        url = f"{base_url}{query}&rows={max_rows}&cursor={cursor}"
        try:
            payload = _crossref_get(url, headers, params, delay)
            msg = payload["message"]
            items = msg.get("items") or []
            if not items:
                break
            cursor = quote(msg.get("next-cursor") or "", safe="")
            for item in items:
                try:
                    journal = (item.get("container-title") or ["None"])[0]
                except (KeyError, IndexError, TypeError):
                    journal = "None"
                doi = item.get("DOI")
                if not doi:
                    continue
                title = (item.get("title") or ["None"])[0]
                rows.append(
                    {
                        "doi": doi,
                        "title": title,
                        "journal": journal,
                        "issn": issn,
                        "query": query.strip('"'),
                    }
                )
            time.sleep(delay)
            if not msg.get("next-cursor"):
                break
        except Exception as exc:
            logger.error("Crossref search failed for %s %s: %s", query, issn, exc)
            break
    return pd.DataFrame(rows)


@tool(
    name="crossref_search",
    description="Search Crossref for Elsevier journal papers matching keywords. Defaults to the last 5 years and the built-in materials ISSN list. Reuses stored DOIs for the same query.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Natural language query (used as slug/label)"},
            "keywords": {"type": "array", "items": {"type": "string"}, "description": "Crossref search phrases"},
            "start_date": {"type": "string", "description": "YYYY-MM start (default: 5 years ago)"},
            "end_date": {"type": "string", "description": "YYYY-MM end (default: this month)"},
            "journal_issns": {"type": "array", "items": {"type": "string"}, "description": "ISSN list (default: built-in 27 journals)"},
            "force_search": {"type": "boolean", "description": "Ignore cached DOIs and search again"},
            "slug": {"type": "string", "description": "Optional run name"},
        },
        "required": ["query", "keywords"],
    },
)
def crossref_search(
    query: str,
    keywords: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    journal_issns: Optional[List[str]] = None,
    force_search: bool = False,
    slug: Optional[str] = None,
) -> dict:
    from ..config import slugify

    cfg = get_config()
    if not cfg.email:
        return {"success": False, "error": "CROSSREF_EMAIL is required", "query_id": None, "dois": []}

    if not start_date or not end_date:
        start_date, end_date = default_date_range(5)
    issns = journal_issns or load_default_issns()
    slug = slug or slugify(query)

    existing = None if force_search else db.find_query(slug, keywords, start_date, end_date, issns)
    if existing is not None:
        stored = db.dois_for_query(existing)
        return {
            "success": True,
            "query_id": existing,
            "slug": slug,
            "reused": True,
            "n_dois": len(stored),
            "dois_sample": stored[:5],
            "error": None,
        }

    query_id = db.create_query(slug, query, keywords, "user", start_date, end_date, issns)
    chunks = yearly_chunks(start_date, end_date)
    tasks = []
    for kw in keywords:
        exact = f'"{kw}"'
        for issn in issns:
            for a, b in chunks:
                tasks.append((exact, a, b, issn, cfg.email, cfg.max_rows, cfg.crossref_api_base, cfg.crossref_delay))

    logger.info("Running %s Crossref searches serially (delay=%.1fs)", len(tasks), cfg.crossref_delay)
    frames = []
    for t in pbar(tasks, desc="Crossref"):
        try:
            df = _search_one(*t)
            if len(df):
                frames.append(df)
        except Exception as exc:
            logger.error("Search task failed: %s", exc)
        time.sleep(cfg.crossref_delay)

    if frames:
        all_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["doi"])
        db.upsert_dois(query_id, all_df.to_dict("records"))
        out_csv = cfg.query_dir(slug) / "dois.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        all_df.to_csv(out_csv, index=False)
    else:
        out_csv = None

    stored = db.dois_for_query(query_id)
    return {
        "success": True,
        "query_id": query_id,
        "slug": slug,
        "reused": False,
        "n_dois": len(stored),
        "csv_path": str(out_csv) if out_csv else None,
        "dois_sample": stored[:5],
        "error": None,
    }
