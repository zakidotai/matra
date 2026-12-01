"""XML → paper text, tables, MatSciBERT tokens, and regex features."""

from __future__ import annotations

import logging
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import List, Optional

from bs4 import BeautifulSoup
from joblib import Parallel, delayed

from ..config import get_config
from ..progress import begin_step, end_step, pbar
from ..registry import tool
from ..run_cmd import ensure_inference_sidecars
from .caption_limit import MATSCIBERT_MAX_LENGTH, append_trimmed_log, encode_caption, trimmed_log_path

logger = logging.getLogger(__name__)


def _ready(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _matskraft_paths(cfg=None) -> List[str]:
    cfg = cfg or get_config()
    return [str(p) for p in (cfg.composition_dir, cfg.composition_dir.parent, cfg.preprocess_dir)]


def _add_matskraft_paths(cfg=None) -> None:
    # Prefer the inference copy (html.unescape patched) over downloading_and_preprocessing.
    for s in _matskraft_paths(cfg):
        if s not in sys.path:
            sys.path.insert(0, s)


def get_paper_text(xml_path: str) -> dict:
    with open(xml_path, encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "xml")
    paper = {
        "Title": " ".join(soup.find("dc:title").text.split(",")).strip() if soup.find("dc:title") else "",
        "Abstract": (
            soup.find("dc:description").text.replace("Abstract", "").replace("\n", "").strip()
            if soup.find("dc:description")
            else ""
        ),
    }
    toc = soup.find("xocs:item-toc")
    snum, sname = [], []
    if toc:
        for s in toc.findAll("xocs:item-toc-entry"):
            try:
                snum.append(s.find("xocs:item-toc-label").contents[0])
                sname.append(s.find("xocs:item-toc-section-title").contents[0])
            except Exception:
                pass
    sname.insert(0, "Abstract")
    snum.insert(0, "")
    for sec in soup.find_all("ce:section-title"):
        if sec.text in sname:
            secid = sname.index(sec.text)
            if "." not in str(snum[secid]):
                body = ""
                for tx in sec.find_next_siblings():
                    body += tx.text.strip().replace("\n", " ") + "\n"
                paper[f"{snum[secid]}_{sec.text}"] = body.strip()
    if paper["Abstract"] == "" and "_Abstract" in paper:
        paper["Abstract"] = paper.pop("_Abstract")
    return paper


def extract_tables(xml_path: str, te) -> list:
    with open(xml_path, encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "xml")
    dois = soup.find_all("xocs:doi")
    doi = dois[0].text if dois else None
    te.doi = doi
    tables, captions, footers = te.get_xml_tables(xml_path)
    res = []
    for t, c, f in zip(tables, captions, footers):
        if len(t) == 1 and len(t[0]) == 1:
            continue
        max_cols = max(len(r) for r in t) if t else 0
        for r in t:
            r += [""] * (max_cols - len(r))
        res.append(
            {
                "doi": doi,
                "act_table": t,
                "caption": c if c is not None else "",
                "footer": f if f is not None else {},
            }
        )
    return res


def process_one_paper(pii: str, xml_path: str, extra_paths: List[str]) -> dict:
    """Parse paper text and tables from one XML. Joblib worker."""
    for s in extra_paths:
        if s not in sys.path:
            sys.path.insert(0, s)
    from mit_table_extractor import TableExtractor

    try:
        text = get_paper_text(xml_path)
    except Exception:
        text = {"Title": "", "Abstract": ""}
    try:
        tables = extract_tables(xml_path, TableExtractor())
    except Exception as exc:
        return {"pii": pii, "text": text, "tables": None, "error": str(exc)}
    if not tables:
        return {"pii": pii, "text": text, "tables": [], "error": "no tables"}
    for t_idx, d in enumerate(tables):
        d["pii"] = pii
        d["t_idx"] = t_idx
    return {"pii": pii, "text": text, "tables": tables, "error": None}


def regex_for_paper(pii: str, tables: list, text: dict, extra_paths: List[str]) -> tuple:
    """Regex composition features for one paper. Joblib worker."""
    for s in extra_paths:
        if s not in sys.path:
            sys.path.insert(0, s)
    from regex_lib import parse_composition

    extracted = {}
    for d in tables:
        t_idx = d["t_idx"]
        extracted[t_idx] = parse_composition((d.get("caption") or "").replace("\n", " "))
        extracted[f"{t_idx}_footer"] = []
        for f in (d.get("footer") or {}).values():
            extracted[f"{t_idx}_footer"] += parse_composition(f)
    if text:
        for section, body in text.items():
            if section not in extracted:
                extracted[section] = parse_composition(body or "")
    else:
        extracted.setdefault("Title", [])
        extracted.setdefault("Abstract", [])
    return pii, extracted


@tool(
    name="prepare_tables",
    description="Parse combined XMLs into MatSKRAFT inference pickles (paper text, tables, tokens, regex).",
    parameters={
        "type": "object",
        "properties": {
            "combined_dir": {"type": "string", "description": "combined_xmls directory"},
            "slug": {"type": "string", "description": "Run name used in pickle filenames"},
            "out_dir": {"type": "string", "description": "Directory for pkl files"},
            "force": {"type": "boolean", "description": "Rebuild even if infer_table_data pickle already exists"},
            "n_workers": {"type": "integer", "description": "Parallel XML workers (default N_WORKERS_XML / SLURM_CPUS_PER_TASK / 8)"},
        },
        "required": ["combined_dir", "slug"],
    },
)
def prepare_tables(
    combined_dir: str,
    slug: str,
    out_dir: Optional[str] = None,
    force: bool = False,
    n_workers: Optional[int] = None,
) -> dict:
    cfg = get_config()
    combined = Path(combined_dir)
    out = Path(out_dir) if out_dir else cfg.query_dir(slug) / "pkls"
    out.mkdir(parents=True, exist_ok=True)
    infer_pkl = out / f"infer_table_data_{slug}.pkl"
    text_pkl = out / f"inference_paper_text_{slug}.pkl"
    regex_pkl = out / f"extracted_regex_{slug}.pkl"
    if not force and _ready(infer_pkl):
        ensure_inference_sidecars(out)
        begin_step("prepare_tables", "skipped (infer pickle already on disk)")
        end_step("prepare_tables", "skipped")
        return {
            "success": True,
            "data_file": str(infer_pkl),
            "text_pkl": str(text_pkl) if text_pkl.is_file() else None,
            "regex_pkl": str(regex_pkl) if regex_pkl.is_file() else None,
            "n_tables": None,
            "n_papers": None,
            "skipped": True,
            "error": None,
        }

    extra_paths = _matskraft_paths(cfg)
    _add_matskraft_paths(cfg)
    from normalize_text import normalize

    workers = n_workers or cfg.n_workers_xml
    piis = sorted(p.name for p in combined.iterdir() if p.is_dir())
    paper_jobs = []
    for pii in piis:
        xml = combined / pii / f"{pii}.xml"
        if xml.is_file():
            paper_jobs.append((pii, str(xml), extra_paths))

    begin_step("prepare_tables", f"{len(paper_jobs)} papers, {workers} workers")
    parsed = Parallel(n_jobs=workers)(
        delayed(process_one_paper)(*t) for t in pbar(paper_jobs, desc="Tables")
    ) if paper_jobs else []

    text_data = {}
    pii_table_dict = {}
    dropped = []
    for row in parsed:
        pii = row["pii"]
        text_data[pii] = row["text"]
        if row["error"] or not row["tables"]:
            dropped.append(f"{pii}: {row['error'] or 'no tables'}")
            continue
        pii_table_dict[pii] = row["tables"]

    table_pkl = out / f"pii_table_dict_{slug}.pkl"
    pickle.dump(text_data, open(text_pkl, "wb"))
    pickle.dump(pii_table_dict, open(table_pkl, "wb"))

    try:
        from transformers import AutoTokenizer
    except ImportError:
        return {
            "success": False,
            "error": "transformers is required for table tokenization. Use the MatSKRAFT conda env (MATRA_EXTRACT_PYTHON).",
            "text_pkl": str(text_pkl),
            "table_pkl": str(table_pkl),
        }

    tokenizer = AutoTokenizer.from_pretrained(
        str(cfg.matscibert_dir()),
        cache_dir=str(cfg.cache_dir),
        model_max_length=512,
        local_files_only=True,
    )
    data = []
    trimmed_rows = []
    table_items = [(pii, t_idx, d) for pii in sorted(pii_table_dict) for t_idx, d in enumerate(pii_table_dict[pii])]
    for pii, t_idx, d in pbar(table_items, desc="Tokenize tables"):
        d["num_rows"] = len(d["act_table"])
        d["num_cols"] = len(d["act_table"][0]) if d["act_table"] else 0
        d["num_cells"] = d["num_rows"] * d["num_cols"]
        table_vec = [normalize(cell) for row in d["act_table"] for cell in row]
        tok = tokenizer(table_vec, max_length=50, truncation=True)
        d["input_ids"] = tok["input_ids"]
        d["attention_mask"] = tok["attention_mask"]
        caption = normalize(d.get("caption") or "")
        ids, mask, original = encode_caption(tokenizer, caption, MATSCIBERT_MAX_LENGTH)
        d["caption_input_ids"] = [ids]
        d["caption_attention_mask"] = [mask]
        if original > MATSCIBERT_MAX_LENGTH:
            preview = " ".join(caption.split())
            if len(preview) > 400:
                preview = preview[:397] + "..."
            trimmed_rows.append(
                "\t".join([str(pii), str(t_idx), str(original), str(MATSCIBERT_MAX_LENGTH), preview])
            )
        data.append(d)

    log_path = trimmed_log_path(cfg.query_dir(slug), slug)
    if trimmed_rows:
        if log_path.is_file():
            log_path.unlink()
        append_trimmed_log(log_path, trimmed_rows)

    pickle.dump(data, open(infer_pkl, "wb"))
    if not data:
        return {
            "success": False,
            "error": "No tables extracted from XMLs",
            "data_file": str(infer_pkl),
            "n_tables": 0,
            "n_papers": 0,
        }

    regex_jobs = []
    by_pii = defaultdict(list)
    for d in data:
        by_pii[d["pii"]].append(d)
    for pii in sorted(by_pii):
        regex_jobs.append((pii, by_pii[pii], text_data.get(pii) or {}, extra_paths))
    regex_rows = Parallel(n_jobs=workers)(
        delayed(regex_for_paper)(*t) for t in pbar(regex_jobs, desc="Regex features")
    ) if regex_jobs else []
    extracted_regex = defaultdict(dict, {pii: feat for pii, feat in regex_rows})
    pickle.dump(extracted_regex, open(regex_pkl, "wb"))

    ensure_inference_sidecars(out)

    drop_file = out / f"drop_papers_{slug}.txt"
    if dropped:
        drop_file.write_text("\n".join(dropped), encoding="utf-8")

    end_step("prepare_tables", f"{len(data)} tables / {len(pii_table_dict)} papers")
    return {
        "success": True,
        "data_file": str(infer_pkl),
        "text_pkl": str(text_pkl),
        "regex_pkl": str(regex_pkl),
        "n_tables": len(data),
        "n_papers": len(pii_table_dict),
        "error": None,
    }
