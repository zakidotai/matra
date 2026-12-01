"""Build a paper metadata CSV and copy XMLs into combined_xmls/."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Optional

import pandas as pd
from bs4 import BeautifulSoup
from joblib import Parallel, delayed

from ..config import get_config
from ..progress import begin_step, end_step, pbar
from ..registry import tool

logger = logging.getLogger(__name__)


def _ready(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _soup_text(soup, *names):
    for name in names:
        el = soup.find(name)
        if el and el.text:
            return el.text.strip()
    return None


def process_one_xml(journal_name: str, pii: str, xml_path: str, combined_dir: str) -> dict:
    """Copy one XML into combined_xmls and parse metadata. Joblib worker."""
    xml = Path(xml_path)
    dest = Path(combined_dir) / pii
    dest.mkdir(parents=True, exist_ok=True)
    dest_xml = dest / xml.name
    if not dest_xml.exists():
        shutil.copy2(xml, dest_xml)
    title = abstracts = doi = None
    try:
        with open(xml, encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "xml")
        title = _soup_text(soup, "dc:title")
        abstracts = _soup_text(soup, "dc:description")
        doi = (_soup_text(soup, "doi", "xocs:doi") or "").lower()
    except Exception as exc:
        logger.warning("Parse failed %s: %s", xml_path, exc)
        doi = doi or ""
    return {
        "title": title,
        "abstracts": abstracts,
        "doi": doi or "",
        "pii": pii,
        "journal": journal_name,
    }


@tool(
    name="prepare_corpus",
    description="Extract DOI/title/abstract/PII from downloaded XMLs and copy them into combined_xmls/{pii}/.",
    parameters={
        "type": "object",
        "properties": {
            "corpus_dir": {"type": "string", "description": "Directory with journal/PII XMLs"},
            "output_csv": {"type": "string", "description": "Optional metadata CSV path"},
            "force": {"type": "boolean", "description": "Rebuild even if combined_xmls and corpus.csv already exist"},
            "n_workers": {"type": "integer", "description": "Parallel XML workers (default N_WORKERS_XML / SLURM_CPUS_PER_TASK / 8)"},
        },
        "required": ["corpus_dir"],
    },
)
def prepare_corpus(
    corpus_dir: str,
    output_csv: Optional[str] = None,
    force: bool = False,
    n_workers: Optional[int] = None,
) -> dict:
    corpus = Path(corpus_dir)
    if not corpus.is_dir():
        return {"success": False, "error": f"Not a directory: {corpus_dir}"}

    combined = corpus / "combined_xmls"
    csv_path = Path(output_csv) if output_csv else corpus.parent / "corpus.csv"
    if (
        not force
        and combined.is_dir()
        and any(p.is_dir() for p in combined.iterdir())
        and _ready(csv_path)
    ):
        n = sum(1 for p in combined.iterdir() if p.is_dir())
        begin_step("prepare_corpus", f"skipped ({n} articles already on disk)")
        end_step("prepare_corpus", "skipped")
        return {
            "success": True,
            "output_csv": str(csv_path),
            "combined_dir": str(combined),
            "total_articles": n,
            "skipped": True,
            "error": None,
        }

    combined.mkdir(parents=True, exist_ok=True)
    jobs = []
    journals = sorted(d for d in corpus.iterdir() if d.is_dir() and d.name != "combined_xmls")
    for journal in journals:
        for pii_dir in sorted(p for p in journal.iterdir() if p.is_dir()):
            xml = pii_dir / f"{pii_dir.name}.xml"
            if xml.is_file():
                jobs.append((journal.name, pii_dir.name, str(xml), str(combined)))

    workers = n_workers or get_config().n_workers_xml
    begin_step("prepare_corpus", f"{len(jobs)} XML files, {workers} workers")
    records = Parallel(n_jobs=workers)(
        delayed(process_one_xml)(*t) for t in pbar(jobs, desc="Corpus XML")
    ) if jobs else []

    df = pd.DataFrame(records)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    end_step("prepare_corpus", f"{len(df)} articles")
    return {
        "success": True,
        "output_csv": str(csv_path),
        "combined_dir": str(combined),
        "total_articles": len(df),
        "error": None,
    }
