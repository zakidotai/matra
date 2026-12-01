"""Build kg-gen graphs for the first N lightweight-alloy abstracts.

Talks to a local OpenAI-compatible server (vLLM). Gemma 3 270M is small, so
the first abstract is a smoke test: empty entities or a request error stops
the run before the rest of the corpus.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from openai import OpenAI

from kg_gen import KGGen
from kg_gen.models import Graph
from kg_gen.steps._3_deduplicate import DeduplicateMethod

ENTITY_SCHEMA = {
    "type": "object",
    "properties": {"entities": {"type": "array", "items": {"type": "string"}}},
    "required": ["entities"],
    "additionalProperties": False,
}
RELATION_SCHEMA = {
    "type": "object",
    "properties": {
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "predicate": {"type": "string"},
                    "object": {"type": "string"},
                },
                "required": ["subject", "predicate", "object"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["relations"],
    "additionalProperties": False,
}


def _load_papers(corpus_csv: Path, limit: int) -> list[dict]:
    df = pd.read_csv(corpus_csv)
    if "pii" not in df.columns:
        raise SystemExit(f"{corpus_csv} has no pii column")
    abs_col = "abstracts" if "abstracts" in df.columns else "abstract"
    if abs_col not in df.columns:
        raise SystemExit(f"{corpus_csv} has no abstract column")
    df = df.dropna(subset=["pii"]).head(int(limit))
    rows = []
    for rec in df.to_dict(orient="records"):
        rows.append(
            {
                "pii": str(rec["pii"]),
                "doi": str(rec.get("doi") or ""),
                "title": str(rec.get("title") or ""),
                "abstract": "" if pd.isna(rec.get(abs_col)) else str(rec.get(abs_col) or ""),
            }
        )
    return rows


def _usable(graph: Graph) -> bool:
    return bool(graph.entities) or bool(graph.relations)


def _served_model(model: str) -> str:
    for prefix in ("hosted_vllm/", "openai/"):
        if model.startswith(prefix):
            return model[len(prefix) :]
    return model


def _chat_json(client: OpenAI, model: str, system: str, user: str, name: str, schema: dict, max_tokens: int) -> dict:
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": name, "schema": schema, "strict": True},
        },
    )
    content = response.choices[0].message.content or "{}"
    return json.loads(content)


def extract_graph(client: OpenAI, model: str, text: str, max_tokens: int) -> Graph:
    """kg-gen steps: entities, then subject-predicate-object triples.

    DSPy's adapter asks Gemma 3 270M for a Python field named entities, and the
    model writes code instead. vLLM json_schema decoding forces the same two
    objects kg-gen expects.
    """
    extracted = _chat_json(
        client,
        model,
        "Extract materials-science entities from the abstract. "
        "Return JSON with an entities array of short names. No explanation.",
        text,
        "entities_response",
        ENTITY_SCHEMA,
        max_tokens,
    )
    entities = []
    seen = set()
    for item in extracted.get("entities") or []:
        name = " ".join(str(item).split())
        key = name.casefold()
        if name and key not in seen:
            seen.add(key)
            entities.append(name)
    relations = set()
    edges = set()
    if len(entities) >= 2:
        listed = "\n".join(f"- {name}" for name in entities)
        raw = _chat_json(
            client,
            model,
            "Extract factual triples that the abstract states between the listed entities. "
            "subject and object must be copied from the list. predicate is a short relation. "
            "Return JSON only.",
            f"Entities:\n{listed}\n\nAbstract:\n{text}",
            "relations_response",
            RELATION_SCHEMA,
            max_tokens,
        )
        allowed = {name.casefold(): name for name in entities}
        for item in raw.get("relations") or []:
            if not isinstance(item, dict):
                continue
            subject = allowed.get(str(item.get("subject", "")).strip().casefold())
            obj = allowed.get(str(item.get("object", "")).strip().casefold())
            predicate = " ".join(str(item.get("predicate") or "").split())
            if subject and obj and predicate and subject != obj:
                relations.add((subject, predicate, obj))
                edges.add(predicate)
    return Graph(entities=set(entities), edges=edges, relations=relations)


def _write_paper(path: Path, paper: dict, graph: Graph, error: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pii": paper["pii"],
        "doi": paper["doi"],
        "title": paper["title"],
        "error": error,
        "entities": sorted(graph.entities) if graph else [],
        "edges": sorted(graph.edges) if graph else [],
        "relations": [list(r) for r in graph.relations] if graph else [],
        "entity_clusters": (
            {k: sorted(v) for k, v in graph.entity_clusters.items()}
            if graph and graph.entity_clusters
            else None
        ),
        "edge_clusters": (
            {k: sorted(v) for k, v in graph.edge_clusters.items()}
            if graph and graph.edge_clusters
            else None
        ),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument(
        "--model",
        default="hosted_vllm/google/gemma-3-270m-it",
        help="LiteLLM model id. hosted_vllm uses chat completions against api-base.",
    )
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument(
        "--provider",
        choices=["local", "openai"],
        default="local",
        help="local uses the vLLM server. openai uses KGGen.generate and OPENAI_API_KEY from the repo .env",
    )
    parser.add_argument("--openai-model", default="openai/gpt-4o-mini")
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")

    out = Path(args.output_dir)
    papers = _load_papers(Path(args.corpus_csv), args.limit)
    if not papers:
        raise SystemExit("No papers to process")

    if args.provider == "openai":
        import os

        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not openai_key:
            raise SystemExit("OPENAI_API_KEY is missing from .env")
        served = None
        client = None
        kg = KGGen(
            model=args.openai_model,
            temperature=0.0,
            max_tokens=args.max_tokens,
            api_key=openai_key,
        )
        out = out / "openai"
    else:
        served = _served_model(args.model)
        client = OpenAI(base_url=args.api_base, api_key=args.api_key)
        kg = KGGen(
            model=args.model,
            temperature=0.0,
            max_tokens=args.max_tokens,
            api_key=args.api_key,
            api_base=args.api_base,
        )

    papers_dir = out / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)

    graphs: list[Graph] = []
    n_ok = 0
    for i, paper in enumerate(papers):
        dest = papers_dir / f"{paper['pii']}.json"
        text = paper["abstract"].strip()
        print(f"[{i + 1}/{len(papers)}] {paper['pii']} chars={len(text)}", flush=True)
        if not text:
            empty = Graph(entities=set(), edges=set(), relations=set())
            _write_paper(dest, paper, empty, "empty abstract")
            if i == 0:
                raise SystemExit("Smoke test failed: first abstract is empty")
            continue
        try:
            if args.provider == "openai":
                graph = kg.generate(
                    input_data=text,
                    context="materials science abstract",
                    deduplication_method=DeduplicateMethod.SEMHASH,
                )
            else:
                graph = extract_graph(client, served, text, args.max_tokens)
                graph = kg.deduplicate(graph, method=DeduplicateMethod.SEMHASH)
        except Exception as exc:
            traceback.print_exc()
            empty = Graph(entities=set(), edges=set(), relations=set())
            _write_paper(dest, paper, empty, str(exc))
            if i == 0:
                raise SystemExit(f"Smoke test failed: {exc}") from exc
            continue
        if not _usable(graph):
            _write_paper(dest, paper, graph, "no entities or relations")
            if i == 0:
                raise SystemExit("Smoke test failed: model returned an empty graph")
            continue
        _write_paper(dest, paper, graph, None)
        graphs.append(graph)
        n_ok += 1
        print(
            f"  entities={len(graph.entities)} relations={len(graph.relations)}",
            flush=True,
        )
        if args.smoke_only:
            print(json.dumps({"success": True, "smoke_only": True, "pii": paper["pii"]}))
            return

    if not graphs:
        raise SystemExit("No usable graphs; skipping aggregate")

    combined = kg.aggregate(graphs)
    combined = kg.deduplicate(combined, method=DeduplicateMethod.SEMHASH)
    KGGen.export_graph(combined, str(out / "combined.json"))
    KGGen.visualize(combined, str(out / "combined.html"), open_in_browser=False)
    summary = {
        "success": True,
        "n_papers": len(papers),
        "n_with_graph": n_ok,
        "n_entities": len(combined.entities),
        "n_relations": len(combined.relations),
        "combined_json": str(out / "combined.json"),
        "combined_html": str(out / "combined.html"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
