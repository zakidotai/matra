"""Extract MatSciBERT / Matscholar named entities from paper abstracts.

Inference follows MatSciBERT/ner/ner_inference.ipynb (ChemDataExtractor word
tokens, BERT-CRF, BIO decode). Sequences longer than 512 wordpieces are split
into adjacent windows so no abstract is truncated.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import get_config
from ..ner import ENTITY_TYPES, MATSCHOLAR_LABELS, MAX_SEQ_LEN
from ..progress import begin_step, end_step, pbar
from ..registry import tool

logger = logging.getLogger(__name__)

_DEFAULT_NER_MODEL = Path(
    "/home/mzaki4/scr16_mshiel10/mzaki4/mzaki4/zenodo/MatSciBERT/ner/models/matscholar"
)


def _ready(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def ner_model_dir(override: Optional[str] = None) -> Path:
    if override:
        return Path(override)
    env = os.getenv("MATRA_NER_MODEL", "").strip()
    if env:
        return Path(env)
    cfg = get_config()
    local = cfg.models_dir / "ner_matscholar"
    if (local / "pytorch_model.bin").is_file():
        return local
    if (_DEFAULT_NER_MODEL / "pytorch_model.bin").is_file():
        return _DEFAULT_NER_MODEL
    return local


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_WORD_SPLIT = re.compile(r"\S+")
_USE_CDE = True


def _fallback_word_sentences(text: str) -> List[List[str]]:
    chunks = [c.strip() for c in _SENT_SPLIT.split(text.strip()) if c.strip()]
    if not chunks:
        chunks = [text.strip()] if text.strip() else []
    sents = []
    for chunk in chunks:
        words = _WORD_SPLIT.findall(chunk)
        if words:
            sents.append(words)
    return sents


def _word_sentences(text: str) -> List[List[str]]:
    from ..ner.normalize_text import normalize

    normed = normalize(text)
    global _USE_CDE
    if _USE_CDE:
        try:
            from chemdataextractor.doc import Paragraph

            para = Paragraph(normed)
            sents = []
            for sent in para.tokens:
                words = [t.text for t in sent if t.text and not t.text.isspace()]
                if words:
                    sents.append(words)
            if sents:
                return sents
        except Exception as exc:
            logger.info("ChemDataExtractor tokenizer unavailable (%s); using regex fallback", exc)
            _USE_CDE = False
    return _fallback_word_sentences(normed)


def _n_wordpieces(tokenizer, words: Sequence[str]) -> int:
    enc = tokenizer(list(words), is_split_into_words=True, add_special_tokens=True)
    return len(enc["input_ids"])


def window_words(tokenizer, words: Sequence[str], max_length: int = MAX_SEQ_LEN) -> List[List[str]]:
    """Split a sentence into word windows that each encode to <= max_length ids."""
    words = list(words)
    if not words:
        return []
    if _n_wordpieces(tokenizer, words) <= max_length:
        return [words]
    windows: List[List[str]] = []
    start = 0
    n = len(words)
    while start < n:
        lo, hi = 1, n - start
        best = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if _n_wordpieces(tokenizer, words[start : start + mid]) <= max_length:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        chunk = words[start : start + best]
        if _n_wordpieces(tokenizer, chunk) > max_length:
            logger.warning("Skipping a word that alone exceeds %s wordpieces", max_length)
            start += 1
            continue
        windows.append(chunk)
        start += best
    return windows


def _encode_tags(tags: Sequence[Sequence[str]], encodings, tag2id: Dict[str, int]) -> List[List[int]]:
    labels = [[tag2id[tag] for tag in doc] for doc in tags]
    encoded = []
    for doc_labels, doc_offset in zip(labels, encodings["offset_mapping"]):
        doc_enc = np.ones(len(doc_offset), dtype=int) * -100
        arr = np.array(doc_offset)
        first_pieces = (arr[:, 0] == 0) & (arr[:, 1] != 0)
        n_first = int(first_pieces.sum())
        if n_first != len(doc_labels):
            raise ValueError(f"Label alignment failed: {n_first} pieces vs {len(doc_labels)} words")
        doc_enc[first_pieces] = doc_labels
        encoded.append(doc_enc.tolist())
    return encoded


def _bio_spans(tokens: Sequence[str], tags: Sequence[str]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = defaultdict(list)
    i = 0
    n = len(tokens)
    while i < n:
        tag = tags[i]
        if not tag or tag[0] != "B":
            i += 1
            continue
        etype = tag[2:]
        parts = [tokens[i]]
        j = i + 1
        while j < n and tags[j][0] == "I" and tags[j][2:] == etype:
            parts.append(tokens[j])
            j += 1
        span = " ".join(parts).strip().strip(".,;:()[]")
        if span:
            out[etype].append(span)
        i = j
    return dict(out)


def _merge_entity_dicts(parts: Iterable[Dict[str, List[str]]]) -> Dict[str, List[str]]:
    merged: Dict[str, List[str]] = {k: [] for k in ENTITY_TYPES}
    seen = {k: set() for k in ENTITY_TYPES}
    for part in parts:
        for etype, values in part.items():
            bucket = merged.setdefault(etype, [])
            seen_set = seen.setdefault(etype, set())
            for val in values:
                key = val.casefold()
                if key in seen_set:
                    continue
                seen_set.add(key)
                bucket.append(val)
    return {k: v for k, v in merged.items() if v}


def _load_model(encoder_name: str, weights: Path, cache_dir: Path, device):
    import torch
    from transformers import AutoConfig

    from ..ner.bert_crf import BERT_CRF

    num_labels = len(MATSCHOLAR_LABELS)
    config = AutoConfig.from_pretrained(
        encoder_name,
        num_labels=num_labels,
        cache_dir=str(cache_dir),
        revision="main",
        use_auth_token=None,
    )
    model = BERT_CRF(encoder_name, device, config, str(cache_dir))
    state = torch.load(str(weights / "pytorch_model.bin"), map_location="cpu")
    model.load_state_dict(state)
    return model.to(device)


def _predict_windows(
    model,
    tokenizer,
    windows: List[List[str]],
    device,
    batch_size: int,
) -> List[Dict[str, List[str]]]:
    import torch

    if not windows:
        return []
    tag2id = {tag: i for i, tag in enumerate(MATSCHOLAR_LABELS)}
    id2tag = {i: tag for tag, i in tag2id.items()}
    model.eval()
    entities: List[Dict[str, List[str]]] = []
    with torch.no_grad():
        for start in pbar(range(0, len(windows), batch_size), desc="NER batches"):
            batch_words = windows[start : start + batch_size]
            dummy = [["O"] * len(w) for w in batch_words]
            encodings = tokenizer(
                batch_words,
                is_split_into_words=True,
                return_offsets_mapping=True,
                max_length=MAX_SEQ_LEN,
                padding="max_length",
                truncation=False,
            )
            labels = _encode_tags(dummy, encodings, tag2id)
            batch = {
                "input_ids": torch.tensor(encodings["input_ids"], device=device),
                "attention_mask": torch.tensor(encodings["attention_mask"], device=device),
                "labels": torch.tensor(labels, device=device),
            }
            if "token_type_ids" in encodings:
                batch["token_type_ids"] = torch.tensor(encodings["token_type_ids"], device=device)
            logits = model(**batch)[1]
            pred_ids = logits.argmax(dim=-1).cpu().numpy()
            lab = batch["labels"].cpu().numpy()
            for words, prediction, label in zip(batch_words, pred_ids, lab):
                tags = [id2tag[int(p)] for p, l in zip(prediction, label) if int(l) != -100]
                if len(tags) != len(words):
                    n = min(len(tags), len(words))
                    words, tags = words[:n], tags[:n]
                entities.append(_bio_spans(words, tags))
    return entities


def _build_windows(tokenizer, abstract: str) -> Tuple[List[List[str]], int]:
    sents = _word_sentences(abstract)
    windows: List[List[str]] = []
    n_split = 0
    for sent in sents:
        chunks = window_words(tokenizer, sent)
        if len(chunks) > 1:
            n_split += 1
        windows.extend(chunks)
    return windows, n_split


def extract_entities_for_abstracts(
    rows: List[dict],
    tokenizer,
    model,
    device,
    batch_size: int,
) -> List[dict]:
    jobs: List[Tuple[int, List[str]]] = []
    n_split = 0
    window_lists: List[List[List[str]]] = []
    for i, row in enumerate(pbar(rows, desc="Tokenize abstracts")):
        text = row.get("abstract") or ""
        if not str(text).strip():
            window_lists.append([])
            continue
        windows, split = _build_windows(tokenizer, str(text))
        n_split += split
        window_lists.append(windows)
        for w in windows:
            jobs.append((i, w))

    parsed: List[List[Dict[str, List[str]]]] = [[] for _ in rows]
    if jobs:
        all_windows = [w for _, w in jobs]
        begin_step("ner_forward", f"{len(all_windows)} windows, batch {batch_size}")
        ents = _predict_windows(model, tokenizer, all_windows, device, batch_size)
        for (idx, _), ent in zip(jobs, ents):
            parsed[idx].append(ent)
        end_step("ner_forward", f"{n_split} sentences windowed")

    out = []
    for row, parts, windows in zip(rows, parsed, window_lists):
        entities = _merge_entity_dicts(parts)
        out.append(
            {
                "pii": row["pii"],
                "doi": row.get("doi") or "",
                "entities": entities,
                "n_entities": sum(len(v) for v in entities.values()),
                "n_windows": len(windows),
            }
        )
    return out, n_split


def _load_abstract_rows(corpus_csv: Path, limit: Optional[int]) -> List[dict]:
    df = pd.read_csv(corpus_csv)
    if "pii" not in df.columns:
        raise ValueError(f"{corpus_csv} has no pii column")
    abs_col = "abstracts" if "abstracts" in df.columns else "abstract"
    if abs_col not in df.columns:
        raise ValueError(f"{corpus_csv} has no abstract column")
    df = df.dropna(subset=["pii"])
    df[abs_col] = df[abs_col].fillna("")
    if limit and limit > 0:
        df = df.head(int(limit))
    rows = []
    for rec in df.to_dict(orient="records"):
        rows.append(
            {
                "pii": str(rec["pii"]),
                "doi": str(rec.get("doi") or ""),
                "abstract": rec.get(abs_col) or "",
            }
        )
    return rows


def _write_sqlite(path: Path, records: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "CREATE TABLE abstract_ner (pii TEXT PRIMARY KEY, doi TEXT, entities TEXT, n_entities INTEGER, n_windows INTEGER)"
        )
        conn.executemany(
            "INSERT INTO abstract_ner (pii, doi, entities, n_entities, n_windows) VALUES (?, ?, ?, ?, ?)",
            [
                (
                    r["pii"],
                    r["doi"],
                    json.dumps(r["entities"], ensure_ascii=False),
                    int(r["n_entities"]),
                    int(r["n_windows"]),
                )
                for r in records
            ],
        )
        conn.commit()
    finally:
        conn.close()


def _run_inference(
    slug: str,
    corpus_csv: Path,
    output_csv: Path,
    sqlite_path: Path,
    model_dir: Path,
    limit: Optional[int],
    batch_size: int,
    force: bool,
) -> dict:
    import torch
    from transformers import AutoTokenizer

    cfg = get_config()
    if not force and _ready(output_csv):
        return {
            "success": True,
            "csv_path": str(output_csv),
            "sqlite_path": str(sqlite_path) if sqlite_path.is_file() else None,
            "skipped": True,
            "error": None,
        }
    if not corpus_csv.is_file():
        return {"success": False, "error": f"Corpus CSV not found: {corpus_csv}"}
    if not (model_dir / "pytorch_model.bin").is_file():
        return {"success": False, "error": f"NER weights not found in {model_dir}"}

    encoder = cfg.matscibert_dir()
    encoder_name = str(encoder) if (Path(encoder) / "config.json").is_file() else "m3rg-iitd/matscibert"
    cache_dir = cfg.cache_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("NER device=%s encoder=%s weights=%s", device, encoder_name, model_dir)

    rows = _load_abstract_rows(corpus_csv, limit)
    n_with_abs = sum(1 for r in rows if str(r["abstract"]).strip())
    begin_step("extract_abstract_ner", f"{len(rows)} papers, {n_with_abs} abstracts, {device}")

    tokenizer = AutoTokenizer.from_pretrained(
        encoder_name,
        cache_dir=str(cache_dir),
        use_fast=True,
        revision="main",
        use_auth_token=None,
        model_max_length=MAX_SEQ_LEN,
    )
    model = _load_model(encoder_name, model_dir, cache_dir, device)
    records, n_split = extract_entities_for_abstracts(rows, tokenizer, model, device, batch_size)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        [
            {
                "pii": r["pii"],
                "doi": r["doi"],
                "entities": json.dumps(r["entities"], ensure_ascii=False),
                "n_entities": r["n_entities"],
                "n_windows": r["n_windows"],
            }
            for r in records
        ]
    )
    df.to_csv(output_csv, index=False)
    _write_sqlite(sqlite_path, records)
    n_hit = int((df["n_entities"] > 0).sum())
    end_step("extract_abstract_ner", f"{n_hit}/{len(df)} papers with entities -> {output_csv}")
    return {
        "success": True,
        "csv_path": str(output_csv),
        "sqlite_path": str(sqlite_path),
        "n_papers": int(len(df)),
        "n_with_abstract": n_with_abs,
        "n_with_entities": n_hit,
        "n_sentences_windowed": int(n_split),
        "device": str(device),
        "model_dir": str(model_dir),
        "error": None,
    }


def _invoke_extract_python(argv: List[str]) -> dict:
    import subprocess

    from ..run_cmd import extract_python

    py = extract_python()
    cmd = [py, "-m", "matra", *argv]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    logger.info("Re-running NER with extract python: %s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(Path(__file__).resolve().parents[2]))
    tail = ((proc.stdout or "") + (proc.stderr or ""))[-4000:]
    if proc.returncode != 0:
        return {"success": False, "error": tail or f"exit {proc.returncode}"}
    # CLI prints JSON on stdout
    text = (proc.stdout or "").strip()
    try:
        start = text.rfind("{")
        return json.loads(text[start:])
    except Exception:
        return {"success": True, "raw": text, "error": None}


def _has_runtime() -> bool:
    try:
        import torch  # noqa: F401
        from torchcrf import CRF  # noqa: F401
        from transformers import AutoTokenizer  # noqa: F401

        from ..ner.bert_crf import BERT_CRF  # noqa: F401

        return True
    except Exception:
        return False


@tool(
    name="extract_abstract_ner",
    description=(
        "Run MatSciBERT Matscholar NER on paper abstracts. "
        "Reads corpus.csv (pii + abstracts), writes a CSV and SQLite DB keyed by PII "
        "whose values are dictionaries of entity types (MAT, PRO, APL, CMT, DSC, SMT, SPL). "
        "Abstracts longer than 512 wordpieces are windowed, never truncated. "
        "Requires the extract conda env / GPU; prefer submit_abstract_ner_job for a corpus."
    ),
    parameters={
        "type": "object",
        "properties": {
            "slug": {"type": "string", "description": "Run slug under MATRA_DATA_DIR/runs/{slug}"},
            "corpus_csv": {"type": "string", "description": "Override path to corpus.csv"},
            "output_csv": {"type": "string", "description": "Output CSV path"},
            "limit": {"type": "integer", "description": "Only the first N papers (for tests)"},
            "batch_size": {"type": "integer", "description": "NER batch size (default 16)"},
            "model_dir": {"type": "string", "description": "Directory with pytorch_model.bin"},
            "force": {"type": "boolean", "description": "Overwrite existing outputs"},
        },
        "required": ["slug"],
    },
)
def extract_abstract_ner(
    slug: str,
    corpus_csv: Optional[str] = None,
    output_csv: Optional[str] = None,
    limit: Optional[int] = None,
    batch_size: int = 16,
    model_dir: Optional[str] = None,
    force: bool = False,
) -> dict:
    cfg = get_config()
    qdir = cfg.query_dir(slug)
    csv_in = Path(corpus_csv) if corpus_csv else qdir / "corpus.csv"
    csv_out = Path(output_csv) if output_csv else qdir / f"{slug}_abstract_ner.csv"
    sqlite_path = csv_out.with_suffix(".sqlite")
    weights = ner_model_dir(model_dir)

    if not _has_runtime():
        argv = ["abstract-ner", "--slug", slug]
        if corpus_csv:
            argv += ["--corpus-csv", corpus_csv]
        if output_csv:
            argv += ["--output-csv", output_csv]
        if limit:
            argv += ["--limit", str(int(limit))]
        if batch_size:
            argv += ["--batch-size", str(int(batch_size))]
        if model_dir:
            argv += ["--model-dir", model_dir]
        if force:
            argv.append("--force")
        return _invoke_extract_python(argv)

    return _run_inference(
        slug=slug,
        corpus_csv=csv_in,
        output_csv=csv_out,
        sqlite_path=sqlite_path,
        model_dir=weights,
        limit=limit,
        batch_size=int(batch_size or 16),
        force=force,
    )
