"""SQLite master database of queries, DOIs, and downloaded papers."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .config import get_config

SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY,
    slug TEXT NOT NULL,
    natural_language TEXT,
    start_date TEXT,
    end_date TEXT,
    issns TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS keywords (
    id INTEGER PRIMARY KEY,
    query_id INTEGER NOT NULL,
    keyword TEXT NOT NULL,
    source TEXT NOT NULL,
    FOREIGN KEY (query_id) REFERENCES queries(id)
);

CREATE TABLE IF NOT EXISTS dois (
    doi TEXT PRIMARY KEY,
    title TEXT,
    journal TEXT,
    issn TEXT,
    first_seen_query_id INTEGER,
    retrieved_at TEXT
);

CREATE TABLE IF NOT EXISTS query_dois (
    query_id INTEGER NOT NULL,
    doi TEXT NOT NULL,
    PRIMARY KEY (query_id, doi),
    FOREIGN KEY (query_id) REFERENCES queries(id),
    FOREIGN KEY (doi) REFERENCES dois(doi)
);

CREATE TABLE IF NOT EXISTS papers (
    doi TEXT PRIMARY KEY,
    pii TEXT,
    xml_path TEXT,
    status TEXT NOT NULL,
    downloaded_at TEXT,
    error TEXT,
    FOREIGN KEY (doi) REFERENCES dois(doi)
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    query_id INTEGER NOT NULL,
    csv_path TEXT,
    composition_pkl TEXT,
    property_pkl TEXT,
    status TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    FOREIGN KEY (query_id) REFERENCES queries(id)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connect(db_path: Optional[Path] = None):
    path = Path(db_path or get_config().db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def find_query(
    slug: str,
    keywords: List[str],
    start_date: str,
    end_date: str,
    issns: List[str],
) -> Optional[int]:
    keyset = sorted(k.lower() for k in keywords)
    issn_key = ",".join(sorted(issns))
    with connect() as conn:
        rows = conn.execute(
            "SELECT id FROM queries WHERE slug=? AND start_date=? AND end_date=? AND issns=?",
            (slug, start_date, end_date, issn_key),
        ).fetchall()
        for row in rows:
            stored = [
                r["keyword"].lower()
                for r in conn.execute(
                    "SELECT keyword FROM keywords WHERE query_id=? ORDER BY keyword",
                    (row["id"],),
                )
            ]
            if stored == keyset:
                return row["id"]
    return None


def create_query(
    slug: str,
    natural_language: str,
    keywords: List[str],
    keyword_source: str,
    start_date: str,
    end_date: str,
    issns: List[str],
) -> int:
    issn_key = ",".join(sorted(issns))
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO queries (slug, natural_language, start_date, end_date, issns, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (slug, natural_language, start_date, end_date, issn_key, _now()),
        )
        query_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO keywords (query_id, keyword, source) VALUES (?, ?, ?)",
            [(query_id, k, keyword_source) for k in keywords],
        )
        return query_id


def upsert_dois(query_id: int, rows: Iterable[Dict[str, str]]) -> int:
    inserted = 0
    with connect() as conn:
        for row in rows:
            doi = row["doi"].lower().strip()
            existing = conn.execute("SELECT doi FROM dois WHERE doi=?", (doi,)).fetchone()
            if not existing:
                conn.execute(
                    "INSERT INTO dois (doi, title, journal, issn, first_seen_query_id, retrieved_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (doi, row.get("title"), row.get("journal"), row.get("issn"), query_id, _now()),
                )
                inserted += 1
            conn.execute(
                "INSERT OR IGNORE INTO query_dois (query_id, doi) VALUES (?, ?)",
                (query_id, doi),
            )
    return inserted


def dois_for_query(query_id: int) -> List[Dict[str, str]]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT d.doi, d.title, d.journal, d.issn, p.pii, p.xml_path, p.status
            FROM query_dois qd
            JOIN dois d ON d.doi = qd.doi
            LEFT JOIN papers p ON p.doi = d.doi
            WHERE qd.query_id = ?
            """,
            (query_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def paper_status(doi: str) -> Optional[Dict[str, str]]:
    with connect() as conn:
        row = conn.execute("SELECT * FROM papers WHERE doi=?", (doi.lower(),)).fetchone()
        return dict(row) if row else None


def mark_paper(
    doi: str,
    status: str,
    pii: Optional[str] = None,
    xml_path: Optional[str] = None,
    error: Optional[str] = None,
) -> None:
    doi = doi.lower()
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO papers (doi, pii, xml_path, status, downloaded_at, error)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(doi) DO UPDATE SET
                pii=COALESCE(excluded.pii, papers.pii),
                xml_path=COALESCE(excluded.xml_path, papers.xml_path),
                status=excluded.status,
                downloaded_at=excluded.downloaded_at,
                error=excluded.error
            """,
            (doi, pii, xml_path, status, _now() if status == "downloaded" else None, error),
        )


def create_run(query_id: int) -> int:
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO runs (query_id, status, started_at) VALUES (?, ?, ?)",
            (query_id, "running", _now()),
        )
        return cur.lastrowid


def finish_run(
    run_id: int,
    status: str,
    csv_path: Optional[str] = None,
    composition_pkl: Optional[str] = None,
    property_pkl: Optional[str] = None,
) -> None:
    with connect() as conn:
        conn.execute(
            """
            UPDATE runs SET status=?, csv_path=?, composition_pkl=?, property_pkl=?, finished_at=?
            WHERE id=?
            """,
            (status, csv_path, composition_pkl, property_pkl, _now(), run_id),
        )


def seed_papers_from_csv(csv_path: str) -> int:
    """Register already-downloaded papers from a corpus CSV (doi, pii, journal)."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    count = 0
    with connect() as conn:
        for _, row in df.iterrows():
            doi = str(row.get("doi") or row.get("DOI") or "").lower().strip()
            if not doi:
                continue
            pii = str(row.get("pii") or "")
            journal = str(row.get("journal") or row.get("Journal") or "")
            title = str(row.get("title") or row.get("Title") or "")
            conn.execute(
                "INSERT OR IGNORE INTO dois (doi, title, journal, issn, retrieved_at) VALUES (?, ?, ?, ?, ?)",
                (doi, title, journal, None, _now()),
            )
            conn.execute(
                """
                INSERT INTO papers (doi, pii, xml_path, status, downloaded_at)
                VALUES (?, ?, ?, 'downloaded', ?)
                ON CONFLICT(doi) DO UPDATE SET status='downloaded', pii=COALESCE(excluded.pii, papers.pii)
                """,
                (doi, pii, None, _now()),
            )
            count += 1
    return count
