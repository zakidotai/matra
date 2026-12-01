"""Keep MatSciBERT caption sequences within the 512-token position-embedding limit."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Sequence, Tuple

# BERT / MatSciBERT absolute position embeddings are length 512.
MATSCIBERT_MAX_LENGTH = 512


def _preview(text: str, limit: int = 400) -> str:
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3] + "..."


def truncate_token_batch(
    input_ids: Sequence[Sequence[int]],
    attention_mask: Sequence[Sequence[int]],
    max_length: int = MATSCIBERT_MAX_LENGTH,
) -> Tuple[list, list, List[int]]:
    """Slice each sequence to ``max_length``. Return ids, mask, and original lengths that were cut."""
    ids_out, mask_out, trimmed = [], [], []
    masks = list(attention_mask or [])
    for i, seq in enumerate(input_ids or []):
        seq = list(seq)
        mask = list(masks[i]) if i < len(masks) else [1] * len(seq)
        if len(seq) > max_length:
            trimmed.append(len(seq))
            seq = seq[:max_length]
            mask = mask[:max_length]
        ids_out.append(seq)
        mask_out.append(mask)
    return ids_out, mask_out, trimmed


def append_trimmed_log(log_path: Path, rows: Sequence[str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not log_path.is_file()
    with log_path.open("a", encoding="utf-8") as handle:
        if new_file:
            handle.write("pii\ttable_index\toriginal_tokens\tkept_tokens\tcaption\n")
        for row in rows:
            handle.write(row + "\n")


def encode_caption(tokenizer, caption: str, max_length: int = MATSCIBERT_MAX_LENGTH):
    """Tokenize one caption, truncating to ``max_length``. Returns ids, mask, original length."""
    text = caption or ""
    full = tokenizer.encode(text, add_special_tokens=True, truncation=False)
    original = len(full)
    if original > max_length:
        ids = tokenizer.encode(text, add_special_tokens=True, truncation=True, max_length=max_length)
    else:
        ids = full
    return ids, [1] * len(ids), original


def sanitize_infer_captions(
    data_file: str,
    log_path: str,
    max_length: int = MATSCIBERT_MAX_LENGTH,
) -> dict:
    """Truncate caption token ids already stored in an infer pickle and log every cut.

    Existing runs skip table preparation when the pickle is on disk, so this runs
    before the GNNs and rewrites the pickle in place.
    """
    path = Path(data_file)
    if not path.is_file():
        return {"success": True, "n_trimmed": 0, "log_path": log_path, "error": None}

    tables = pickle.load(open(path, "rb"))
    rows = []
    n_trimmed = 0
    changed = False
    for table in tables:
        ids = table.get("caption_input_ids") or []
        mask = table.get("caption_attention_mask") or []
        new_ids, new_mask, trimmed = truncate_token_batch(ids, mask, max_length)
        if not trimmed:
            continue
        changed = True
        n_trimmed += 1
        table["caption_input_ids"] = new_ids
        table["caption_attention_mask"] = new_mask
        original = max(trimmed)
        rows.append(
            "\t".join(
                [
                    str(table.get("pii") or ""),
                    str(table.get("t_idx") if table.get("t_idx") is not None else ""),
                    str(original),
                    str(max_length),
                    _preview(table.get("caption") or ""),
                ]
            )
        )

    if changed:
        pickle.dump(tables, open(path, "wb"))
    if rows:
        append_trimmed_log(Path(log_path), rows)
    return {
        "success": True,
        "n_trimmed": n_trimmed,
        "log_path": str(log_path),
        "rewritten": changed,
        "error": None,
    }


def trimmed_log_path(run_dir: Path, slug: str) -> Path:
    return Path(run_dir) / f"trimmed_captions_{slug}.log"
