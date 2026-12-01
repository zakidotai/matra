"""MatSciBERT relation classification on paragraphs or sentences.

Named entities come from the Matscholar NER model. Each ordered pair of
non-overlapping entities in a sentence is then labeled by the relation
classifier. That classifier has no "no relation" class: every pair receives
one of the 16 synthesis-relation labels.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..registry import tool
from ..relation import MARKER_TOKENS, MAX_SEQ_LEN, RELATION_LABELS

logger = logging.getLogger(__name__)

_DEFAULT_RC_WEIGHTS = Path(
    "/home/mzaki4/scr16_mshiel10/mzaki4/mzaki4/zenodo/MatSciBERT/relation_classification/model/pytorch_model.bin"
)
_MARKED = re.compile(r"\[E1\].*?\[/E1\]", re.DOTALL)
_MARKED2 = re.compile(r"\[E2\].*?\[/E2\]", re.DOTALL)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_WORD = re.compile(r"\S+")

_CACHE: Dict[tuple, tuple] = {}


def rc_weights_path(override: Optional[str] = None) -> Path:
    if override:
        path = Path(override)
        if path.is_dir():
            path = path / "pytorch_model.bin"
        return path
    env = os.getenv("MATRA_RC_MODEL", "").strip()
    if env:
        path = Path(env)
        return path / "pytorch_model.bin" if path.is_dir() else path
    return _DEFAULT_RC_WEIGHTS


def _has_runtime() -> bool:
    try:
        import torch  # noqa: F401
        from transformers import AutoTokenizer  # noqa: F401

        from ..ner.bert_crf import BERT_CRF  # noqa: F401
        from ..relation.bert_rc import BERT_RC  # noqa: F401

        return True
    except Exception:
        return False


def _split_sentences(text: str) -> List[str]:
    from ..ner.normalize_text import normalize

    normed = normalize(text).strip()
    if not normed:
        return []
    try:
        from chemdataextractor.doc import Paragraph

        sents = [s.text.strip() for s in Paragraph(normed).sentences if s.text and s.text.strip()]
        if sents:
            return sents
    except Exception as exc:
        logger.info("ChemDataExtractor sentence split unavailable (%s); using regex", exc)
    chunks = [c.strip() for c in _SENT_SPLIT.split(normed) if c.strip()]
    return chunks or [normed]


def _token_spans(sentence: str) -> List[Tuple[str, int, int]]:
    try:
        from chemdataextractor.doc import Paragraph

        spans = []
        for sent in Paragraph(sentence).tokens:
            for tok in sent:
                word = tok.text
                if not word or word.isspace():
                    continue
                start = getattr(tok, "start", None)
                end = getattr(tok, "end", None)
                if isinstance(start, int) and isinstance(end, int) and sentence[start:end] == word:
                    spans.append((word, start, end))
        if spans:
            return spans
    except Exception:
        pass
    return [(m.group(), m.start(), m.end()) for m in _WORD.finditer(sentence)]


def _parse_marked(sentence: str) -> Tuple[str, Tuple[int, int], Tuple[int, int], str, str]:
    """Return clean text, e1 span, e2 span, e1 string, e2 string."""
    if not (_MARKED.search(sentence) and _MARKED2.search(sentence)):
        raise ValueError("Marked sentence needs [E1]...[/E1] and [E2]...[/E2]")
    clean = ""
    spans: Dict[str, Tuple[int, int]] = {}
    texts: Dict[str, str] = {}
    i = 0
    start_clean = 0
    open_tag = None
    while i < len(sentence):
        if sentence.startswith("[E1]", i):
            open_tag = "e1"
            start_clean = len(clean)
            i += 4
            continue
        if sentence.startswith("[/E1]", i):
            spans["e1"] = (start_clean, len(clean))
            texts["e1"] = clean[start_clean:]
            open_tag = None
            i += 5
            continue
        if sentence.startswith("[E2]", i):
            open_tag = "e2"
            start_clean = len(clean)
            i += 4
            continue
        if sentence.startswith("[/E2]", i):
            spans["e2"] = (start_clean, len(clean))
            texts["e2"] = clean[start_clean:]
            open_tag = None
            i += 5
            continue
        clean += sentence[i]
        i += 1
    if "e1" not in spans or "e2" not in spans:
        raise ValueError("Could not parse entity markers")
    return clean, spans["e1"], spans["e2"], texts["e1"], texts["e2"]


def _overlaps(a: dict, b: dict) -> bool:
    return not (a["end"] <= b["start"] or b["end"] <= a["start"])


_POS_GRAMMAR = r"""
QP: {<CD>+<NN.*>+}
QP: {<CD>+}
NP: {<DT|PRP\$>?<JJ.*>*<NN.*>+}
VP: {<MD>?<RB.*>*<VB.*>+<RP|RB.*>*}
"""
_POS_LINKS = {
    ("NP", "NP"),
    ("NP", "VP"),
    ("VP", "NP"),
    ("VP", "VP"),
    ("QP", "NP"),
    ("NP", "QP"),
    ("QP", "VP"),
    ("VP", "QP"),
}
_OXIDATION = {"i", "ii", "iii", "iv", "v", "vi"}
_UNIT = re.compile(
    r"^(mmol|mol|ml|l|g|mg|kg|ug|wt|vol|%|eq|h|hr|min|s|m|mm|um|°c|c)$",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"^[<>≥≤~≈]*\d")
_CHEMICAL = re.compile(r"[0-9]|[-/]")
_POS_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-/.:][A-Za-z0-9]+)*|[^\s]")
_parser = None


def _pos_parser():
    global _parser
    if _parser is None:
        from nltk import RegexpParser

        _parser = RegexpParser(_POS_GRAMMAR)
    return _parser


def _looks_chemical(word: str) -> bool:
    token = word.strip(".,;:()[]")
    if len(token) < 2 or not any(c.isalpha() for c in token):
        return False
    return _CHEMICAL.search(token) is not None


def _trim_span(sentence: str, start: int, end: int) -> Tuple[int, int]:
    while end > start and sentence[end - 1] in ".,;:":
        end -= 1
    while start < end and sentence[start] in ".,;:()[]":
        start += 1
    while end > start and sentence[end - 1] in "()[]":
        end -= 1
    return start, end


def _make_chunk(sentence: str, word_spans, wstart: int, wend: int, label: str) -> Optional[dict]:
    start, end = _trim_span(sentence, word_spans[wstart][1], word_spans[wend - 1][2])
    surface = sentence[start:end].strip()
    if not surface:
        return None
    return {
        "text": surface,
        "type": label,
        "pos": label,
        "start": start,
        "end": end,
        "wstart": wstart,
        "wend": wend,
        "source": "pos",
    }


def _is_oxidation(chunk: dict, words: Sequence[str]) -> bool:
    surface = " ".join(words[chunk["wstart"] : chunk["wend"]]).strip("()[]").lower()
    return surface in _OXIDATION


def _is_brand(chunk: dict, tagged: Sequence[Tuple[str, str]], words: Sequence[str]) -> bool:
    if _is_oxidation(chunk, words):
        return False
    tags = [tagged[i][1] for i in range(chunk["wstart"], chunk["wend"])]
    return bool(tags) and all(tag in {"NNP", "NNPS"} for tag in tags)


def _merge_noun_chunks(chunks: List[dict], words: Sequence[str], tagged: Sequence[Tuple[str, str]]) -> List[dict]:
    merged = list(chunks)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        nxt = [merged[0]]
        for chunk in merged[1:]:
            prev = nxt[-1]
            gap = words[prev["wend"] : chunk["wstart"]]
            gap_ok = all(tok in "()[],;" or tok.lower() in _OXIDATION for tok in gap)
            brand_break = "(" in gap and _is_brand(chunk, tagged, words)
            if (
                prev["pos"] == "NP"
                and chunk["pos"] == "NP"
                and gap_ok
                and not brand_break
                and chunk["wstart"] - prev["wend"] <= 4
            ):
                start, end = prev["start"], chunk["end"]
                nxt[-1] = {
                    "text": "",
                    "type": "NP",
                    "pos": "NP",
                    "start": start,
                    "end": end,
                    "wstart": prev["wstart"],
                    "wend": chunk["wend"],
                    "source": "pos",
                }
                changed = True
            else:
                nxt.append(chunk)
        merged = nxt
    return merged


def _refine_quantities(chunks: List[dict], words: Sequence[str], word_spans, sentence: str) -> List[dict]:
    """Keep a quantity to the number plus its unit. The following chemical becomes its own span."""
    refined = []
    for chunk in chunks:
        if chunk["pos"] == "VP" and not any(ch.isalpha() for ch in chunk["text"]):
            continue
        if chunk["pos"] != "QP":
            refined.append(chunk)
            continue
        keep = []
        rest = []
        for index in range(chunk["wstart"], chunk["wend"]):
            token = words[index].strip(".,;:()[]")
            if not rest and (_NUMBER.match(token) or _UNIT.match(token)):
                keep.append(index)
            else:
                rest.append(index)
        if keep:
            built = _make_chunk(sentence, word_spans, keep[0], keep[-1] + 1, "QP")
            if built:
                refined.append(built)
        if rest:
            built = _make_chunk(sentence, word_spans, rest[0], rest[-1] + 1, "NP")
            if built:
                refined.append(built)
        if not keep and not rest:
            refined.append(chunk)
    return refined


def _pos_token_spans(sentence: str) -> List[Tuple[str, int, int]]:
    """Split punctuation off words so POS chunks do not swallow bracketed names."""
    return [(match.group(), match.start(), match.end()) for match in _POS_TOKEN.finditer(sentence)]


def _pos_chunks(sentence: str, word_spans: Sequence[Tuple[str, int, int]]) -> List[dict]:
    import nltk
    from nltk.tree import Tree

    words = [word for word, _, _ in word_spans]
    if not words:
        return []
    tagged = nltk.pos_tag(words)
    tree = _pos_parser().parse(tagged)
    raw = []
    index = 0
    for node in tree:
        if isinstance(node, Tree):
            width = len(node)
            chunk = _make_chunk(sentence, word_spans, index, index + width, node.label())
            if chunk:
                raw.append(chunk)
            index += width
            continue
        word, tag = node
        if tag == "CD" or _looks_chemical(word):
            label = "QP" if tag == "CD" else "NP"
            chunk = _make_chunk(sentence, word_spans, index, index + 1, label)
            if chunk:
                raw.append(chunk)
        index += 1
    raw = _refine_quantities(raw, words, word_spans, sentence)
    merged = _merge_noun_chunks(raw, words, tagged)
    for chunk in merged:
        chunk["text"] = sentence[chunk["start"] : chunk["end"]].strip()
    return [chunk for chunk in merged if chunk["text"]]


def _syntax_pairs(chunks: Sequence[dict]) -> List[Tuple[int, int, str]]:
    pairs = []
    for i in range(len(chunks) - 1):
        left, right = chunks[i], chunks[i + 1]
        if _overlaps(left, right):
            continue
        if (left["pos"], right["pos"]) not in _POS_LINKS:
            continue
        pairs.append((i, i + 1, f"{left['pos']}-{right['pos']}"))
        pairs.append((i + 1, i, f"{right['pos']}-{left['pos']}"))
    return pairs


def _apply_ner_types(chunks: List[dict], ner_entities: Sequence[dict]) -> List[dict]:
    """Label POS spans with an NER type when they cover the same words, and keep NER spans POS missed."""
    leftovers = []
    for ent in ner_entities:
        width = max(1, ent["end"] - ent["start"])
        best = None
        best_overlap = 0
        for chunk in chunks:
            overlap = min(ent["end"], chunk["end"]) - max(ent["start"], chunk["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                best = chunk
        if best is not None and best_overlap >= 0.5 * width:
            best["type"] = ent["type"]
            best["source"] = "ner+pos"
            continue
        leftovers.append(
            {
                "text": ent["text"],
                "type": ent["type"],
                "pos": None,
                "start": ent["start"],
                "end": ent["end"],
                "source": "ner",
            }
        )
    return leftovers


def _nearest_chunk(span: dict, chunks: Sequence[dict]) -> Optional[int]:
    best = None
    best_dist = None
    for i, chunk in enumerate(chunks):
        if _overlaps(span, chunk):
            continue
        if span["end"] <= chunk["start"]:
            dist = chunk["start"] - span["end"]
        else:
            dist = span["start"] - chunk["end"]
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best = i
    return best


def _bio_entities(sentence: str, words: Sequence[Tuple[str, int, int]], tags: Sequence[str]) -> List[dict]:
    entities = []
    i = 0
    n = min(len(words), len(tags))
    while i < n:
        tag = tags[i]
        if not tag or tag[0] != "B":
            i += 1
            continue
        etype = tag[2:]
        j = i + 1
        while j < n and tags[j][0] == "I" and tags[j][2:] == etype:
            j += 1
        start = words[i][1]
        end = words[j - 1][2]
        surface = sentence[start:end].strip()
        if surface:
            entities.append({"text": surface, "type": etype, "start": start, "end": end})
        i = j
    return entities


def _window_slices(tokenizer, words: Sequence[str]) -> List[Tuple[int, int]]:
    from .extract_abstract_ner import _n_wordpieces

    n = len(words)
    slices = []
    start = 0
    while start < n:
        lo, hi = 1, n - start
        best = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if _n_wordpieces(tokenizer, words[start : start + mid]) <= MAX_SEQ_LEN:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if _n_wordpieces(tokenizer, words[start : start + best]) > MAX_SEQ_LEN:
            start += 1
            continue
        slices.append((start, start + best))
        start += best
    return slices


def _ner_tags(model, tokenizer, sentences_words: List[List[str]], device, batch_size: int) -> List[List[str]]:
    import torch

    from ..ner import MATSCHOLAR_LABELS
    from .extract_abstract_ner import _encode_tags

    tag2id = {tag: i for i, tag in enumerate(MATSCHOLAR_LABELS)}
    id2tag = {i: tag for tag, i in tag2id.items()}
    jobs = []
    for sent_i, words in enumerate(sentences_words):
        if not words:
            continue
        for a, b in _window_slices(tokenizer, words):
            jobs.append((sent_i, a, b, words[a:b]))
    tags = [["O"] * len(words) for words in sentences_words]
    if not jobs:
        return tags
    model.eval()
    with torch.no_grad():
        for start in range(0, len(jobs), batch_size):
            batch_jobs = jobs[start : start + batch_size]
            batch_words = [job[3] for job in batch_jobs]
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
            pred_ids = model(**batch)[1].argmax(dim=-1).cpu().numpy()
            lab = batch["labels"].cpu().numpy()
            for job, prediction, label in zip(batch_jobs, pred_ids, lab):
                sent_i, a, b, words = job
                word_tags = [id2tag[int(p)] for p, l in zip(prediction, label) if int(l) != -100]
                n = min(len(word_tags), len(words))
                tags[sent_i][a : a + n] = word_tags[:n]
    return tags


def _tokenize_pair(tokenizer, text: str, e1: Tuple[int, int], e2: Tuple[int, int]) -> dict:
    s1, e1e = e1
    s2, e2e = e2

    def toks(chunk: str) -> List[str]:
        from ..ner.normalize_text import normalize

        return tokenizer.tokenize(normalize(chunk))

    if s1 < s2:
        tokens = (
            toks(text[:s1]) + ["[E1]"] + toks(text[s1:e1e]) + ["[/E1]"]
            + toks(text[e1e:s2]) + ["[E2]"] + toks(text[s2:e2e]) + ["[/E2]"]
            + toks(text[e2e:])
        )
    else:
        tokens = (
            toks(text[:s2]) + ["[E2]"] + toks(text[s2:e2e]) + ["[/E2]"]
            + toks(text[e2e:s1]) + ["[E1]"] + toks(text[s1:e1e]) + ["[/E1]"]
            + toks(text[e1e:])
        )
    s1_idx = tokens.index("[E1]")
    e1_idx = tokens.index("[/E1]")
    s2_idx = tokens.index("[E2]")
    e2_idx = tokens.index("[/E2]")
    if len(tokens) <= MAX_SEQ_LEN - 2:
        tokens = ["[CLS]"] + tokens + ["[SEP]"]
    elif s1_idx < s2_idx:
        rem = (MAX_SEQ_LEN - 2) - (e2_idx - s1_idx + 1)
        if rem < 0:
            raise ValueError("Entity spans are longer than 512 tokens")
        s = max(0, s1_idx - rem // 2)
        e = min(len(tokens) - 1, e2_idx + rem // 2)
        tokens = ["[CLS]"] + tokens[s : e + 1] + ["[SEP]"]
    else:
        rem = (MAX_SEQ_LEN - 2) - (e1_idx - s2_idx + 1)
        if rem < 0:
            raise ValueError("Entity spans are longer than 512 tokens")
        s = max(0, s2_idx - rem // 2)
        e = min(len(tokens) - 1, e1_idx + rem // 2)
        tokens = ["[CLS]"] + tokens[s : e + 1] + ["[SEP]"]
    input_ids = tokenizer.convert_tokens_to_ids(tokens)
    attention_mask = [1] * len(input_ids)
    pad_len = MAX_SEQ_LEN - len(input_ids)
    input_ids += [tokenizer.pad_token_id] * pad_len
    attention_mask += [0] * pad_len
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "entity_markers": [tokens.index("[E1]"), tokens.index("[E2]")],
    }


def _classify_batch(model, tokenizer, pairs: List[dict], device, batch_size: int) -> List[dict]:
    import torch

    if not pairs:
        return []
    encoded = []
    for pair in pairs:
        encoded.append(_tokenize_pair(tokenizer, pair["text"], pair["e1"], pair["e2"]))
    id2label = {i: label for i, label in enumerate(RELATION_LABELS)}
    out = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(encoded), batch_size):
            batch = encoded[start : start + batch_size]
            input_ids = torch.tensor([row["input_ids"] for row in batch], dtype=torch.long, device=device)
            attention_mask = torch.tensor([row["attention_mask"] for row in batch], dtype=torch.long, device=device)
            markers = torch.tensor([row["entity_markers"] for row in batch], dtype=torch.long, device=device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask, entity_markers=markers)
            probs = torch.softmax(logits, dim=-1).cpu()
            for row in probs:
                pred = int(torch.argmax(row).item())
                out.append(
                    {
                        "relation": id2label[pred],
                        "confidence": float(row[pred].item()),
                        "scores": {id2label[j]: float(row[j].item()) for j in range(len(RELATION_LABELS))},
                    }
                )
    return out


def _load_runtime(ner_dir: Path, rc_path: Path, device):
    import torch
    from transformers import AutoConfig, AutoTokenizer

    from ..config import get_config
    from .extract_abstract_ner import _load_model

    cfg = get_config()
    encoder = cfg.matscibert_dir()
    encoder_name = str(encoder) if (Path(encoder) / "config.json").is_file() else "m3rg-iitd/matscibert"
    cache_dir = cfg.cache_dir
    key = (str(ner_dir), str(rc_path), str(device), encoder_name)
    if key in _CACHE:
        return _CACHE[key]

    tokenizer = AutoTokenizer.from_pretrained(
        encoder_name,
        cache_dir=str(cache_dir),
        use_fast=True,
        revision="main",
        use_auth_token=None,
        model_max_length=MAX_SEQ_LEN,
    )
    ner_model = _load_model(encoder_name, ner_dir, cache_dir, device)

    rc_tokenizer = AutoTokenizer.from_pretrained(
        encoder_name,
        cache_dir=str(cache_dir),
        use_fast=True,
        revision="main",
        use_auth_token=None,
        model_max_length=MAX_SEQ_LEN,
    )
    rc_tokenizer.add_tokens(MARKER_TOKENS)
    config = AutoConfig.from_pretrained(encoder_name, cache_dir=str(cache_dir), revision="main")
    config.num_labels = len(RELATION_LABELS)
    from ..relation.bert_rc import BERT_RC

    rc_model = BERT_RC(config, len(rc_tokenizer))
    state = torch.load(str(rc_path), map_location="cpu")
    if "encoder.embeddings.position_ids" in state and not any(
        k.endswith("position_ids") for k, _ in rc_model.named_parameters()
    ) and not any(k.endswith("position_ids") for k, _ in rc_model.named_buffers()):
        state.pop("encoder.embeddings.position_ids")
    rc_model.load_state_dict(state, strict=True)
    rc_model = rc_model.to(device)
    rc_model.eval()
    if rc_model.encoder.embeddings.word_embeddings.weight.size(0) != len(rc_tokenizer):
        raise RuntimeError(
            f"RC embedding rows {rc_model.encoder.embeddings.word_embeddings.weight.size(0)} "
            f"!= tokenizer {len(rc_tokenizer)}"
        )
    bundle = (tokenizer, ner_model, rc_tokenizer, rc_model, device)
    _CACHE[key] = bundle
    logger.info("Loaded NER %s and relation weights %s on %s", ner_dir, rc_path, device)
    return bundle


def _public_entity(ent: dict) -> dict:
    row = {"text": ent["text"], "type": ent.get("type"), "start": ent["start"], "end": ent["end"]}
    if ent.get("pos"):
        row["pos"] = ent["pos"]
    if ent.get("source"):
        row["source"] = ent["source"]
    return row


def _public_relation(pred: dict, ent1: dict, ent2: dict, include_scores: bool, link: Optional[str] = None) -> dict:
    row = {
        "entity1": _public_entity(ent1),
        "entity2": _public_entity(ent2),
        "relation": pred["relation"],
        "confidence": round(pred["confidence"], 4),
    }
    if link:
        row["link"] = link
    if include_scores:
        row["scores"] = {k: round(v, 4) for k, v in pred["scores"].items()}
    return row


def _pair_entities(entities: Sequence[dict], max_pairs: int) -> Tuple[List[Tuple[int, int, Optional[str]]], bool]:
    pair_ids = [
        (i, j, None)
        for i in range(len(entities))
        for j in range(len(entities))
        if i != j and not _overlaps(entities[i], entities[j])
    ]
    truncated = bool(max_pairs and len(pair_ids) > max_pairs)
    if truncated:
        pair_ids = pair_ids[:max_pairs]
    return pair_ids, truncated


def _pos_pair_entities(
    sentence: str,
    word_spans: Sequence[Tuple[str, int, int]],
    ner_entities: Sequence[dict],
    max_pairs: int,
) -> Tuple[List[dict], List[Tuple[int, int, Optional[str]]], bool]:
    chunks = _pos_chunks(sentence, _pos_token_spans(sentence))
    links = _syntax_pairs(chunks)
    for ent in _apply_ner_types(chunks, ner_entities):
        anchor = _nearest_chunk(ent, chunks)
        chunks.append(ent)
        if anchor is None:
            continue
        i = len(chunks) - 1
        target = chunks[anchor]
        links.append((i, anchor, f"{ent.get('pos') or ent['type']}-{target.get('pos') or target['type']}"))
        links.append((anchor, i, f"{target.get('pos') or target['type']}-{ent.get('pos') or ent['type']}"))
    dedup = []
    seen = set()
    for i, j, link in links:
        if (i, j) in seen or _overlaps(chunks[i], chunks[j]):
            continue
        seen.add((i, j))
        dedup.append((i, j, link))
    truncated = bool(max_pairs and len(dedup) > max_pairs)
    if truncated:
        dedup = dedup[:max_pairs]
    return chunks, dedup, truncated


def _run(
    texts: List[str],
    ner_dir: Path,
    rc_path: Path,
    batch_size: int,
    max_pairs: int,
    min_confidence: float,
    include_scores: bool,
    use_pos: bool = False,
) -> dict:
    import torch

    if not (ner_dir / "pytorch_model.bin").is_file():
        return {"success": False, "error": f"NER weights not found in {ner_dir}"}
    if not rc_path.is_file():
        return {"success": False, "error": f"Relation weights not found: {rc_path}"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ner_tokenizer, ner_model, rc_tokenizer, rc_model, device = _load_runtime(ner_dir, rc_path, device)

    paragraphs = []
    pending_pairs = []
    for text in texts:
        original = text or ""
        if _MARKED.search(original) and _MARKED2.search(original):
            clean, e1, e2, t1, t2 = _parse_marked(original)
            ent1 = {"text": t1, "type": None, "start": e1[0], "end": e1[1]}
            ent2 = {"text": t2, "type": None, "start": e2[0], "end": e2[1]}
            slot = {
                "input": original,
                "sentences": [
                    {
                        "text": clean,
                        "entities": [ent1, ent2],
                        "relations": [],
                        "truncated_pairs": False,
                    }
                ],
            }
            paragraphs.append(slot)
            pending_pairs.append(
                {
                    "para": len(paragraphs) - 1,
                    "sent": 0,
                    "text": clean,
                    "e1": e1,
                    "e2": e2,
                    "ent1": ent1,
                    "ent2": ent2,
                }
            )
            continue

        sentences = []
        sent_words = []
        sent_spans = []
        for sentence in _split_sentences(original):
            spans = _token_spans(sentence)
            sentences.append(sentence)
            sent_spans.append(spans)
            sent_words.append([w for w, _, _ in spans])
        tag_rows = _ner_tags(ner_model, ner_tokenizer, sent_words, device, batch_size)
        sent_out = []
        para_index = len(paragraphs)
        for sent_i, sentence in enumerate(sentences):
            ner_entities = _bio_entities(sentence, sent_spans[sent_i], tag_rows[sent_i])
            if use_pos:
                entities, pair_ids, truncated = _pos_pair_entities(
                    sentence, sent_spans[sent_i], ner_entities, max_pairs
                )
            else:
                entities = ner_entities
                pair_ids, truncated = _pair_entities(entities, max_pairs)
            sent_out.append(
                {
                    "text": sentence,
                    "entities": [_public_entity(ent) for ent in entities],
                    "relations": [],
                    "truncated_pairs": truncated,
                    "pairing": "pos" if use_pos else "ner",
                }
            )
            for i, j, link in pair_ids:
                pending_pairs.append(
                    {
                        "para": para_index,
                        "sent": sent_i,
                        "text": sentence,
                        "e1": (entities[i]["start"], entities[i]["end"]),
                        "e2": (entities[j]["start"], entities[j]["end"]),
                        "ent1": entities[i],
                        "ent2": entities[j],
                        "link": link,
                    }
                )
        paragraphs.append({"input": original, "sentences": sent_out})

    predictions = _classify_batch(rc_model, rc_tokenizer, pending_pairs, device, batch_size)
    n_rel = 0
    for pair, pred in zip(pending_pairs, predictions):
        if pred["confidence"] < min_confidence:
            continue
        paragraphs[pair["para"]]["sentences"][pair["sent"]]["relations"].append(
            _public_relation(pred, pair["ent1"], pair["ent2"], include_scores, pair.get("link"))
        )
        n_rel += 1
    for para in paragraphs:
        for sent in para["sentences"]:
            sent["relations"].sort(key=lambda row: row["confidence"], reverse=True)

    n_ent = sum(len(sent["entities"]) for para in paragraphs for sent in para["sentences"])
    return {
        "success": True,
        "device": str(device),
        "n_paragraphs": len(paragraphs),
        "n_entities": n_ent,
        "n_relations": n_rel,
        "use_pos": use_pos,
        "labels": RELATION_LABELS,
        "paragraphs": paragraphs,
        "error": None,
    }


def _invoke_extract_python(payload: dict) -> dict:
    import subprocess

    from ..run_cmd import extract_python

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
        json.dump(payload, handle)
        path = handle.name
    cmd = [extract_python(), "-m", "matra", "relate", "--text-file", path]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    logger.info("Re-running relation classification with %s", extract_python())
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            cwd=str(Path(__file__).resolve().parents[2]),
        )
    finally:
        Path(path).unlink(missing_ok=True)
    if proc.returncode != 0:
        tail = ((proc.stdout or "") + (proc.stderr or ""))[-4000:]
        return {"success": False, "error": tail or f"exit {proc.returncode}"}
    text = (proc.stdout or "").strip()
    try:
        return json.loads(text[text.rfind("{") :])
    except Exception:
        return {"success": False, "error": text[-4000:] or "relation classification returned no JSON"}


@tool(
    name="classify_matscibert_relations",
    description=(
        "Classify relations in materials-science paragraphs or sentences with MatSciBERT. "
        "Matscholar NER finds entities (MAT, PRO, APL, CMT, DSC, SMT, SPL). "
        "The relation model then labels each ordered pair inside a sentence with one of "
        "Amount_Of, Apparatus_Of, Condition_Of, Descriptor_Of, Next_Operation, Number_Of, "
        "Participant_Material, Property_Of, Recipe_Precursor, Recipe_Target, Solvent_Material, "
        "Type_Of, and the other synthesis-relation labels. "
        "There is no negative class, so every scored pair gets a label; use confidence to rank them. "
        "A sentence that already contains [E1]...[/E1] and [E2]...[/E2] is classified directly. "
        "Set use_pos true to assign those spans from part-of-speech chunks when markers are absent: "
        "neighboring noun, verb, and quantity phrases become E1 and E2, and NER labels are copied onto overlapping chunks. "
        "Offsets refer to the normalized sentence text in the result."
    ),
    parameters={
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "One paragraph or sentence. Split into sentences before pairing entities.",
            },
            "texts": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Several paragraphs or sentences, each classified separately.",
            },
            "max_pairs": {
                "type": "integer",
                "description": "Maximum ordered entity pairs scored per sentence (default 64, 0 for all).",
            },
            "min_confidence": {
                "type": "number",
                "description": "Drop relations whose predicted label is below this probability (default 0).",
            },
            "batch_size": {"type": "integer", "description": "Forward-pass batch size (default 8)."},
            "include_scores": {
                "type": "boolean",
                "description": "Include the probability of every relation label.",
            },
            "ner_model_dir": {"type": "string", "description": "Directory containing the NER pytorch_model.bin."},
            "rc_model": {
                "type": "string",
                "description": "Relation-classification weights file or directory.",
            },
            "use_pos": {
                "type": "boolean",
                "description": "When true and the sentence has no [E1]/[E2] markers, choose spans with POS tagging instead of pairing only NER entities.",
            },
        },
        "required": [],
    },
)
def classify_matscibert_relations(
    text: Optional[str] = None,
    texts: Optional[List[str]] = None,
    max_pairs: int = 64,
    min_confidence: float = 0.0,
    batch_size: int = 8,
    include_scores: bool = False,
    ner_model_dir: Optional[str] = None,
    rc_model: Optional[str] = None,
    use_pos: bool = False,
) -> dict:
    items: List[str] = []
    if texts:
        items.extend(str(item) for item in texts if str(item).strip())
    if text and str(text).strip():
        items.append(str(text))
    if not items:
        return {"success": False, "error": "Provide text or texts"}

    from .extract_abstract_ner import ner_model_dir as resolve_ner

    ner_dir = resolve_ner(ner_model_dir)
    weights = rc_weights_path(rc_model)
    payload = {
        "texts": items,
        "max_pairs": int(max_pairs or 0),
        "min_confidence": float(min_confidence or 0),
        "batch_size": int(batch_size or 8),
        "include_scores": bool(include_scores),
        "ner_model_dir": str(ner_dir),
        "rc_model": str(weights),
        "use_pos": bool(use_pos),
    }
    if not _has_runtime():
        return _invoke_extract_python(payload)
    return _run(
        texts=items,
        ner_dir=ner_dir,
        rc_path=weights,
        batch_size=payload["batch_size"],
        max_pairs=payload["max_pairs"],
        min_confidence=payload["min_confidence"],
        include_scores=payload["include_scores"],
        use_pos=payload["use_pos"],
    )


