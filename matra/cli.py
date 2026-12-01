"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

from .config import get_config, set_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)


def _parse_list(value: Optional[str]) -> Optional[List[str]]:
    if not value:
        return None
    if value.endswith(".txt") or value.endswith(".csv"):
        with open(value, encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return [x.strip() for x in value.split(",") if x.strip()]


def _print(result: dict) -> None:
    print(json.dumps(result, indent=2, default=str))
    if not result.get("success", True):
        sys.exit(1)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="matra", description="Materials research agent")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--email", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Full pipeline")
    p_run.add_argument("--query", required=True)
    p_run.add_argument("--email", dest="run_email", default=None)
    p_run.add_argument("--keywords", default=None, help="Comma-separated or file")
    p_run.add_argument("--start-date", default=None)
    p_run.add_argument("--end-date", default=None)
    p_run.add_argument("--journals", default=None, help="Comma-separated ISSNs or file")
    p_run.add_argument("--force-search", action="store_true")
    p_run.add_argument("--skip-extract", action="store_true")
    p_run.add_argument("--slug", default=None)

    p_kw = sub.add_parser("keywords", help="Generate keywords")
    p_kw.add_argument("--query", required=True)
    p_kw.add_argument("--keywords", default=None)

    p_search = sub.add_parser("search", help="Crossref only")
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--email", dest="search_email", default=None)
    p_search.add_argument("--keywords", required=True)
    p_search.add_argument("--start-date", default=None)
    p_search.add_argument("--end-date", default=None)
    p_search.add_argument("--journals", default=None)
    p_search.add_argument("--force-search", action="store_true")

    p_dl = sub.add_parser("download", help="Download XMLs for a query id")
    p_dl.add_argument("--query-id", type=int, required=True)
    p_dl.add_argument("--slug", default=None)

    p_ex = sub.add_parser("extract", help="GNN extraction for an existing downloaded slug")
    p_ex.add_argument("--slug", required=True)
    p_ex.add_argument("--corpus-dir", default=None)
    p_ex.add_argument("--force", action="store_true", help="Rebuild corpus/tables/GNN outputs even if they already exist")

    p_sub = sub.add_parser("submit", help="Submit download+extract as a SLURM GPU job")
    p_sub.add_argument("--query", required=True)
    p_sub.add_argument("--email", dest="submit_email", default=None, help="Crossref contact email (required unless CROSSREF_EMAIL is set)")
    p_sub.add_argument("--keywords", required=True)
    p_sub.add_argument("--start-date", default=None)
    p_sub.add_argument("--end-date", default=None)
    p_sub.add_argument("--journals", default=None)
    p_sub.add_argument("--slug", default=None)
    p_sub.add_argument("--query-id", type=int, default=None)
    p_sub.add_argument("--skip-search", action="store_true")
    p_sub.add_argument("--force-search", action="store_true")
    p_sub.add_argument("--partition", default=None)
    p_sub.add_argument("--time", default=None)
    p_sub.add_argument("--account", default=None)
    p_sub.add_argument("--gpus", type=int, default=1)
    p_sub.add_argument("--cpus", type=int, default=8)
    p_sub.add_argument("--exclude", default=None, help="Nodes to skip, default icgpu04")
    p_sub.add_argument("--nodelist", default=None, help="Pin to a node from scan_gpu_nodes.sh")

    p_seed = sub.add_parser("seed", help="Register already-downloaded papers from a corpus CSV")
    p_seed.add_argument("--csv", required=True)

    p_pt = sub.add_parser("periodic-table", help="Plot element frequency on the periodic table from a composition-property CSV")
    p_pt.add_argument("--csv", default=None, help="MatRA composition-property CSV")
    p_pt.add_argument("--slug", default=None, help="Run slug (finds the CSV under MATRA_DATA_DIR)")
    p_pt.add_argument("--material-class", default=None, help="carbide, oxide, nitride, boride, silicide, ...")
    p_pt.add_argument("--property", dest="property_name", default=None, help="Substring match on Property name, e.g. hardness")
    p_pt.add_argument("--must-contain", default=None, help="Comma-separated element symbols that must all be present")
    p_pt.add_argument("--exclude-elements", default=None, help="Comma-separated symbols to drop, e.g. O")
    p_pt.add_argument("--output-dir", default=None)
    p_pt.add_argument("--cmap", default=None)
    p_pt.add_argument("--linear", action="store_true", help="Linear color scale instead of log")
    p_pt.add_argument("--row-wise", action="store_true", help="Count every CSV row instead of unique compositions")

    p_pk = sub.add_parser("paper-keywords", help="Extract author keywords from downloaded Elsevier XML")
    p_pk.add_argument("--slug", required=True)
    p_pk.add_argument("--corpus-dir", default=None)
    p_pk.add_argument("--output-csv", default=None)
    p_pk.add_argument("--workers", type=int, default=None)
    p_pk.add_argument("--force", action="store_true")

    p_ner = sub.add_parser("abstract-ner", help="Extract MatSciBERT named entities from abstracts")
    p_ner.add_argument("--slug", required=True)
    p_ner.add_argument("--corpus-csv", default=None)
    p_ner.add_argument("--output-csv", default=None)
    p_ner.add_argument("--limit", type=int, default=None)
    p_ner.add_argument("--batch-size", type=int, default=16)
    p_ner.add_argument("--model-dir", default=None)
    p_ner.add_argument("--force", action="store_true")

    p_sner = sub.add_parser("submit-ner", help="Submit abstract NER as a SLURM GPU job")
    p_sner.add_argument("--slug", required=True)
    p_sner.add_argument("--limit", type=int, default=None, help="First N papers only (omit for the full corpus)")
    p_sner.add_argument("--batch-size", type=int, default=16)
    p_sner.add_argument("--model-dir", default=None)
    p_sner.add_argument("--force", action="store_true")
    p_sner.add_argument("--partition", default=None)
    p_sner.add_argument("--time", default=None)
    p_sner.add_argument("--account", default=None)
    p_sner.add_argument("--gpus", type=int, default=1)
    p_sner.add_argument("--cpus", type=int, default=4)
    p_sner.add_argument("--exclude", default=None)
    p_sner.add_argument("--nodelist", default=None)

    p_ng = sub.add_parser("ner-graph", help="Build a browser knowledge graph from abstract NER")
    p_ng.add_argument("--slug", required=True)
    p_ng.add_argument("--ner-csv", default=None)
    p_ng.add_argument("--output-html", default=None)
    p_ng.add_argument("--max-nodes", type=int, default=200)
    p_ng.add_argument("--min-weight", type=int, default=2)
    p_ng.add_argument("--max-edges", type=int, default=1500)

    p_rel = sub.add_parser("relate", help="MatSciBERT NER plus relation classification")
    p_rel.add_argument("--text", default=None, help="Paragraph or sentence")
    p_rel.add_argument("--text-file", default=None, help="JSON file with text or texts")
    p_rel.add_argument("--max-pairs", type=int, default=64)
    p_rel.add_argument("--min-confidence", type=float, default=0.0)
    p_rel.add_argument("--batch-size", type=int, default=8)
    p_rel.add_argument("--include-scores", action="store_true")
    p_rel.add_argument("--ner-model-dir", default=None)
    p_rel.add_argument("--rc-model", default=None)
    p_rel.add_argument(
        "--use-pos",
        action="store_true",
        help="When E1/E2 markers are absent, assign spans from POS chunks",
    )

    sub.add_parser("mcp", help="Start MCP stdio server")
    sub.add_parser("tools", help="List registered tools")

    args = parser.parse_args(argv)
    cfg = get_config()
    if args.data_dir:
        cfg.data_dir = __import__("pathlib").Path(args.data_dir).resolve()
    email = (
        getattr(args, "run_email", None)
        or getattr(args, "search_email", None)
        or getattr(args, "submit_email", None)
        or args.email
    )
    if email:
        cfg.email = email
    set_config(cfg)

    if args.cmd == "mcp":
        from .mcp_server import main as mcp_main
        mcp_main()
        return

    from . import tools as _tools  # noqa: F401
    from . import pipeline as _pipeline  # noqa: F401
    from .registry import get_registry
    from . import db

    if args.cmd == "tools":
        print("\n".join(get_registry().list_tools()))
        return

    if args.cmd == "seed":
        n = db.seed_papers_from_csv(args.csv)
        _print({"success": True, "seeded": n})
        return

    if args.cmd == "keywords":
        from .tools.keywords import generate_keywords
        _print(generate_keywords(args.query, _parse_list(args.keywords)))
        return

    if args.cmd == "search":
        from .tools.crossref import crossref_search
        _print(
            crossref_search(
                query=args.query,
                keywords=_parse_list(args.keywords) or [],
                start_date=args.start_date,
                end_date=args.end_date,
                journal_issns=_parse_list(args.journals),
                force_search=args.force_search,
            )
        )
        return

    if args.cmd == "download":
        from .tools.download import download_articles
        _print(download_articles(args.query_id, slug=args.slug))
        return

    if args.cmd == "extract":
        from .pipeline import extract_from_slug
        _print(extract_from_slug(args.slug, corpus_dir=args.corpus_dir, force=args.force))
        return

    if args.cmd == "submit":
        from .tools.slurm_submit import submit_slurm_job
        _print(
            submit_slurm_job(
                query=args.query,
                keywords=_parse_list(args.keywords) or [],
                start_date=args.start_date,
                end_date=args.end_date,
                journal_issns=_parse_list(args.journals),
                slug=args.slug,
                query_id=args.query_id,
                skip_search=args.skip_search,
                force_search=args.force_search,
                partition=args.partition,
                time=args.time,
                account=args.account,
                gpus=args.gpus,
                cpus=args.cpus,
                exclude=args.exclude,
                nodelist=args.nodelist,
            )
        )
        return

    if args.cmd == "paper-keywords":
        from .tools.extract_paper_keywords import extract_paper_keywords
        _print(
            extract_paper_keywords(
                slug=args.slug,
                corpus_dir=args.corpus_dir,
                output_csv=args.output_csv,
                n_workers=args.workers,
                force=args.force,
            )
        )
        return

    if args.cmd == "abstract-ner":
        from .tools.extract_abstract_ner import extract_abstract_ner
        _print(
            extract_abstract_ner(
                slug=args.slug,
                corpus_csv=args.corpus_csv,
                output_csv=args.output_csv,
                limit=args.limit,
                batch_size=args.batch_size,
                model_dir=args.model_dir,
                force=args.force,
            )
        )
        return

    if args.cmd == "submit-ner":
        from .tools.slurm_submit import submit_abstract_ner_job
        _print(
            submit_abstract_ner_job(
                slug=args.slug,
                limit=args.limit,
                batch_size=args.batch_size,
                model_dir=args.model_dir,
                force=args.force,
                partition=args.partition,
                time=args.time,
                account=args.account,
                gpus=args.gpus,
                cpus=args.cpus,
                exclude=args.exclude,
                nodelist=args.nodelist,
            )
        )
        return

    if args.cmd == "ner-graph":
        from .tools.plot_ner_graph import plot_ner_graph
        _print(
            plot_ner_graph(
                slug=args.slug,
                ner_csv=args.ner_csv,
                output_html=args.output_html,
                max_nodes=args.max_nodes,
                min_weight=args.min_weight,
                max_edges=args.max_edges,
            )
        )
        return

    if args.cmd == "relate":
        from .tools.classify_relations import classify_matscibert_relations

        payload = {}
        if args.text_file:
            payload = json.loads(Path(args.text_file).read_text(encoding="utf-8"))
        _print(
            classify_matscibert_relations(
                text=payload.get("text", args.text),
                texts=payload.get("texts"),
                max_pairs=payload.get("max_pairs", args.max_pairs),
                min_confidence=payload.get("min_confidence", args.min_confidence),
                batch_size=payload.get("batch_size", args.batch_size),
                include_scores=payload.get("include_scores", args.include_scores),
                ner_model_dir=payload.get("ner_model_dir", args.ner_model_dir),
                rc_model=payload.get("rc_model", args.rc_model),
                use_pos=payload.get("use_pos", args.use_pos),
            )
        )
        return

    if args.cmd == "periodic-table":
        from .tools.periodic_table import plot_periodic_table
        _print(
            plot_periodic_table(
                csv_path=args.csv,
                slug=args.slug,
                material_class=args.material_class,
                property_name=args.property_name,
                must_contain=_parse_list(args.must_contain),
                exclude_elements=_parse_list(args.exclude_elements),
                output_dir=args.output_dir,
                cmap=args.cmap,
                log_scale=not args.linear,
                row_wise=args.row_wise,
            )
        )
        return

    if args.cmd == "run":
        from .pipeline import run_pipeline
        _print(
            run_pipeline(
                query=args.query,
                keywords=_parse_list(args.keywords),
                start_date=args.start_date,
                end_date=args.end_date,
                journal_issns=_parse_list(args.journals),
                force_search=args.force_search,
                skip_extract=args.skip_extract,
                slug=args.slug,
            )
        )
        return


if __name__ == "__main__":
    main()
