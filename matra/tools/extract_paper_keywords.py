"""Extract author keywords from Elsevier full-text XML.

Each paper is one XML file. Keywords are the ``ce:keyword`` entries (the text
inside ``ce:text`` when present). Papers are parsed in parallel with joblib.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd
from bs4 import BeautifulSoup
from joblib import Parallel, delayed

from ..config import get_config
from ..progress import begin_step, end_step, pbar
from ..registry import tool

logger = logging.getLogger(__name__)


def _keyword_text(node) -> str:
    text_el = node.find("ce:text")
    raw = text_el.get_text(" ", strip=True) if text_el else node.get_text(" ", strip=True)
    return " ".join(raw.split())


def keywords_from_xml(xml_path: str) -> dict:
    """Parse one XML. Safe to call from a joblib worker."""
    path = Path(xml_path)
    pii = path.parent.name
    doi = ""
    keywords: List[str] = []
    error = None
    try:
        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "xml")
        doi_el = soup.find("xocs:doi") or soup.find("doi")
        if doi_el and doi_el.text:
            doi = doi_el.text.strip()
        seen = set()
        for node in soup.find_all("ce:keyword"):
            text = _keyword_text(node)
            if not text:
                continue
            key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            keywords.append(text)
    except Exception as exc:
        error = str(exc)
        logger.warning("Keyword parse failed %s: %s", xml_path, exc)
    return {
        "pii": pii,
        "doi": doi,
        "n_keywords": len(keywords),
        "keywords": " | ".join(keywords),
        "error": error,
    }


def _xml_jobs(corpus_dir: Path) -> List[str]:
    combined = corpus_dir / "combined_xmls"
    root = combined if combined.is_dir() else corpus_dir
    paths = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        xml = child / f"{child.name}.xml"
        if xml.is_file():
            paths.append(str(xml))
    return paths


@tool(
    name="extract_paper_keywords",
    description=(
        "Read Elsevier XML for a downloaded corpus and write one row per paper with its author keywords. "
        "Parsing is parallel (joblib). Keywords come from ce:keyword / ce:text."
    ),
    parameters={
        "type": "object",
        "properties": {
            "slug": {"type": "string", "description": "Run slug; corpus is MATRA_DATA_DIR/runs/{slug}/corpus"},
            "corpus_dir": {"type": "string", "description": "Override corpus directory"},
            "output_csv": {"type": "string", "description": "Output CSV path"},
            "n_workers": {"type": "integer", "description": "Parallel workers. Default N_WORKERS_XML or SLURM_CPUS_PER_TASK"},
            "force": {"type": "boolean", "description": "Rewrite the CSV even if it already exists"},
        },
        "required": ["slug"],
    },
)
def extract_paper_keywords(
    slug: str,
    corpus_dir: Optional[str] = None,
    output_csv: Optional[str] = None,
    n_workers: Optional[int] = None,
    force: bool = False,
) -> dict:
    cfg = get_config()
    corpus = Path(corpus_dir) if corpus_dir else cfg.query_dir(slug) / "corpus"
    out = Path(output_csv) if output_csv else cfg.query_dir(slug) / f"{slug}_paper_keywords.csv"
    if not force and out.is_file() and out.stat().st_size > 0:
        return {
            "success": True,
            "csv_path": str(out),
            "skipped": True,
            "error": None,
        }
    if not corpus.is_dir():
        return {"success": False, "error": f"Corpus not found: {corpus}"}

    jobs = _xml_jobs(corpus)
    if not jobs:
        return {"success": False, "error": f"No XML files under {corpus}"}

    workers = n_workers or cfg.n_workers_xml
    begin_step("extract_paper_keywords", f"{len(jobs)} papers, {workers} workers")
    rows = Parallel(n_jobs=workers)(
        delayed(keywords_from_xml)(path) for path in pbar(jobs, desc="Keywords")
    )
    df = pd.DataFrame(rows, columns=["pii", "doi", "n_keywords", "keywords", "error"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    freq_path = out.with_name(f"{slug}_keyword_frequency.csv")
    freq = _keyword_counts(df["keywords"])
    freq.to_csv(freq_path, index=False)
    n_with = int((df["n_keywords"] > 0).sum())
    n_err = int(df["error"].notna().sum())
    end_step("extract_paper_keywords", f"{n_with}/{len(df)} papers with keywords -> {out}")
    return {
        "success": True,
        "csv_path": str(out),
        "frequency_csv": str(freq_path),
        "n_papers": int(len(df)),
        "n_with_keywords": n_with,
        "n_without_keywords": int(len(df) - n_with),
        "n_unique_keywords": int(len(freq)),
        "n_errors": n_err,
        "n_workers": int(workers),
        "error": None,
    }


def _keyword_counts(keyword_column) -> pd.DataFrame:
    """Count each keyword once per paper, after lowercasing."""
    from collections import Counter

    counts: Counter = Counter()
    for text in keyword_column.fillna(""):
        seen = set()
        for raw in str(text).split(" | "):
            kw = " ".join(raw.split()).casefold()
            if kw and kw not in seen:
                seen.add(kw)
                counts[kw] += 1
    rows = [{"keyword": kw, "count": n} for kw, n in counts.most_common()]
    return pd.DataFrame(rows, columns=["keyword", "count"])
