"""Deterministic end-to-end pipeline. No LLM required except optional keywords."""

from __future__ import annotations

import logging
from typing import List, Optional

from . import db
from .config import get_config, slugify
from .progress import begin_step
from .registry import tool

logger = logging.getLogger(__name__)


@tool(
    name="run_pipeline",
    description="Run the full materials pipeline: keywords, Crossref, download, extract composition and properties, write a composition-property CSV.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Natural language request"},
            "keywords": {"type": "array", "items": {"type": "string"}},
            "start_date": {"type": "string"},
            "end_date": {"type": "string"},
            "journal_issns": {"type": "array", "items": {"type": "string"}},
            "force_search": {"type": "boolean"},
            "skip_extract": {"type": "boolean", "description": "Stop after XML download"},
            "slug": {"type": "string", "description": "Optional run directory name"},
        },
        "required": ["query"],
    },
)
def run_pipeline(
    query: str,
    keywords: Optional[List[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    journal_issns: Optional[List[str]] = None,
    force_search: bool = False,
    skip_extract: bool = False,
    slug: Optional[str] = None,
) -> dict:
    from .tools.keywords import generate_keywords
    from .tools.crossref import crossref_search
    from .tools.download import download_articles
    from .tools.prepare_xml import prepare_corpus
    from .tools.prepare_tables import prepare_tables
    from .tools.extract_composition import extract_composition
    from .tools.extract_property import extract_property
    from .tools.build_kb import build_database

    steps = []
    begin_step("generate_keywords")
    kw = generate_keywords(query, keywords)
    steps.append({"name": "generate_keywords", "result": {k: kw[k] for k in ("success", "keywords", "source", "error")}})
    if not kw["success"]:
        return {"success": False, "steps": steps, "error": kw.get("error")}

    begin_step("crossref_search", f"keywords={kw['keywords']}")
    search = crossref_search(
        query=query,
        keywords=kw["keywords"],
        start_date=start_date,
        end_date=end_date,
        journal_issns=journal_issns,
        force_search=force_search,
        slug=slug,
    )
    steps.append({"name": "crossref_search", "result": {k: search.get(k) for k in ("success", "query_id", "n_dois", "reused", "error")}})
    if not search["success"]:
        return {"success": False, "steps": steps, "error": search.get("error")}

    query_id = search["query_id"]
    slug = search["slug"]
    run_id = db.create_run(query_id)

    begin_step("download_articles", f"query_id={query_id} slug={slug}")
    dl = download_articles(query_id=query_id, slug=slug)
    steps.append({"name": "download_articles", "result": dl})
    if not dl["success"]:
        db.finish_run(run_id, "failed")
        return {"success": False, "steps": steps, "error": dl.get("error")}

    corpus = prepare_corpus(dl["corpus_dir"])
    steps.append({"name": "prepare_corpus", "result": corpus})
    if not corpus["success"]:
        db.finish_run(run_id, "failed")
        return {"success": False, "steps": steps, "error": corpus.get("error")}

    if skip_extract:
        db.finish_run(run_id, "downloaded")
        return {"success": True, "slug": slug, "query_id": query_id, "csv_path": None, "steps": steps, "error": None}

    begin_step("prepare_tables")
    tables = prepare_tables(corpus["combined_dir"], slug)
    steps.append({"name": "prepare_tables", "result": {k: tables.get(k) for k in ("success", "data_file", "n_tables", "error")}})
    if not tables["success"]:
        db.finish_run(run_id, "failed")
        return {"success": False, "steps": steps, "error": tables.get("error")}

    begin_step("extract_composition", "GNN1 + GNN2 + combine")
    comp = extract_composition(tables["data_file"], slug, paper_text_pkl=tables.get("text_pkl"))
    steps.append({"name": "extract_composition", "result": {k: comp.get(k) for k in ("success", "composition_pkl", "error")}})
    if not comp["success"]:
        db.finish_run(run_id, "failed")
        return {"success": False, "steps": steps, "error": comp.get("error")}

    begin_step("extract_property", "property GNN")
    prop = extract_property(tables["data_file"], slug)
    steps.append({"name": "extract_property", "result": {k: prop.get(k) for k in ("success", "property_pkl", "error")}})
    if not prop["success"]:
        db.finish_run(run_id, "failed")
        return {"success": False, "steps": steps, "error": prop.get("error")}

    begin_step("build_database")
    kb = build_database(comp["composition_pkl"], prop["property_pkl"], slug, journal_name=slug)
    steps.append({"name": "build_database", "result": kb})
    if not kb["success"]:
        db.finish_run(run_id, "failed")
        return {"success": False, "steps": steps, "error": kb.get("error")}

    db.finish_run(
        run_id,
        "done",
        csv_path=kb["csv_path"],
        composition_pkl=comp["composition_pkl"],
        property_pkl=prop["property_pkl"],
    )
    return {
        "success": True,
        "slug": slug,
        "query_id": query_id,
        "csv_path": kb["csv_path"],
        "n_rows": kb.get("n_rows"),
        "steps": steps,
        "error": None,
    }


@tool(
    name="extract_from_slug",
    description="Run table prep, composition GNN, property GNN, and CSV linking for an already-downloaded corpus under a run slug.",
    parameters={
        "type": "object",
        "properties": {
            "slug": {"type": "string"},
            "corpus_dir": {"type": "string", "description": "Override corpus path; default is MATRA_DATA_DIR/runs/{slug}/corpus"},
            "force": {"type": "boolean", "description": "Rebuild corpus/tables/GNN outputs even if they already exist"},
        },
        "required": ["slug"],
    },
)
def extract_from_slug(slug: str, corpus_dir: Optional[str] = None, force: bool = False) -> dict:
    from .tools.prepare_xml import prepare_corpus
    from .tools.prepare_tables import prepare_tables
    from .tools.extract_composition import extract_composition
    from .tools.extract_property import extract_property
    from .tools.build_kb import build_database

    cfg = get_config()
    corpus_dir = corpus_dir or str(cfg.query_dir(slug) / "corpus")
    steps = []
    begin_step("extract_from_slug", slug)
    corpus = prepare_corpus(corpus_dir, force=force)
    steps.append({"name": "prepare_corpus", "result": corpus})
    if not corpus["success"]:
        return {"success": False, "steps": steps, "error": corpus.get("error")}

    begin_step("prepare_tables")
    tables = prepare_tables(corpus["combined_dir"], slug, force=force)
    steps.append({"name": "prepare_tables", "result": {k: tables.get(k) for k in ("success", "data_file", "n_tables", "error", "skipped")}})
    if not tables["success"]:
        return {"success": False, "steps": steps, "error": tables.get("error")}

    begin_step("extract_composition", "GNN1 + GNN2 + combine")
    comp = extract_composition(tables["data_file"], slug, paper_text_pkl=tables.get("text_pkl"), force=force)
    steps.append({"name": "extract_composition", "result": {k: comp.get(k) for k in ("success", "composition_pkl", "error", "skipped")}})
    if not comp["success"]:
        return {"success": False, "steps": steps, "error": comp.get("error")}

    begin_step("extract_property", "property GNN")
    prop = extract_property(tables["data_file"], slug, force=force)
    steps.append({"name": "extract_property", "result": {k: prop.get(k) for k in ("success", "property_pkl", "error")}})
    if not prop["success"]:
        return {"success": False, "steps": steps, "error": prop.get("error")}

    begin_step("build_database")
    kb = build_database(comp["composition_pkl"], prop["property_pkl"], slug, journal_name=slug)
    steps.append({"name": "build_database", "result": kb})
    if not kb["success"]:
        return {"success": False, "steps": steps, "error": kb.get("error")}
    return {
        "success": True,
        "slug": slug,
        "csv_path": kb["csv_path"],
        "n_rows": kb.get("n_rows"),
        "steps": steps,
        "error": None,
    }
