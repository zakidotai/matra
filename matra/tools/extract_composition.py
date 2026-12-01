"""Run MatSKRAFT GNN1 + GNN2 + combine for composition extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..config import get_config
from ..progress import begin_step, end_step
from ..registry import tool
from ..run_cmd import extract_env, run_script
from .caption_limit import sanitize_infer_captions, trimmed_log_path


@tool(
    name="extract_composition",
    description="Run composition GNN1, GNN2, and merge them into composition_{slug}.pkl. Requires GPU and model weights.",
    parameters={
        "type": "object",
        "properties": {
            "data_file": {"type": "string", "description": "infer_table_data pickle"},
            "slug": {"type": "string"},
            "out_dir": {"type": "string"},
            "paper_text_pkl": {"type": "string"},
            "force": {"type": "boolean", "description": "Rerun GNN even if composition pickle already exists"},
        },
        "required": ["data_file", "slug"],
    },
)
def extract_composition(
    data_file: str,
    slug: str,
    out_dir: Optional[str] = None,
    paper_text_pkl: Optional[str] = None,
    force: bool = False,
) -> dict:
    cfg = get_config()
    data_file = str(Path(data_file).resolve())
    out = Path(out_dir) if out_dir else cfg.query_dir(slug) / "pkls"
    out.mkdir(parents=True, exist_ok=True)
    table_dir = Path(data_file).parent
    text_pkl = Path(paper_text_pkl) if paper_text_pkl else table_dir / f"inference_paper_text_{slug}.pkl"
    env = extract_env(table_dir, text_pkl if text_pkl.is_file() else None)
    cwd = cfg.composition_dir

    res1 = out / f"res_gnn1_{slug}.pkl"
    res2 = out / f"res_gnn2_{slug}.pkl"
    final = out / f"composition_{slug}.pkl"
    if not force and final.is_file() and final.stat().st_size > 0:
        begin_step("extract_composition", "skipped (composition pickle already on disk)")
        end_step("extract_composition", "skipped")
        return {
            "success": True,
            "composition_pkl": str(final),
            "gnn1_pkl": str(res1) if res1.is_file() else None,
            "gnn2_pkl": str(res2) if res2.is_file() else None,
            "skipped": True,
            "error": None,
        }

    log_path = trimmed_log_path(cfg.query_dir(slug), slug)
    begin_step("truncate_captions", str(log_path.name))
    trimmed = sanitize_infer_captions(data_file, str(log_path))
    end_step("truncate_captions", f"{trimmed.get('n_trimmed', 0)} captions")

    gnn1 = cfg.gnn1_model()
    gnn2 = cfg.gnn2_model()
    if not gnn1.is_file() or not gnn2.is_file():
        return {
            "success": False,
            "error": f"Missing composition weights in {cfg.models_dir}. Run scripts/fetch_models.sh",
        }

    if not force and res1.is_file() and res1.stat().st_size > 0:
        begin_step("gnn1", "skipped (res pickle already on disk)")
        end_step("gnn1", "skipped")
    else:
        begin_step("gnn1", str(gnn1.name))
        r1 = run_script(
            cwd / "gnn1.py",
            [
                "--data_file", data_file,
                "--model_save_file", str(gnn1),
                "--hidden_layer_sizes", "256", "128", "64",
                "--num_heads", "4", "4", "4",
                "--use_regex_feat",
                "--use_max_freq_feat",
                "--res_file", str(res1),
            ],
            cwd,
            env,
            out / f"gnn1_{slug}.log",
        )
        if not r1["success"]:
            return r1

    if not force and res2.is_file() and res2.stat().st_size > 0:
        begin_step("gnn2", "skipped (res pickle already on disk)")
        end_step("gnn2", "skipped")
    else:
        begin_step("gnn2", str(gnn2.name))
        r2 = run_script(
            cwd / "gnn2.py",
            [
                "--data_file", data_file,
                "--model_save_file", str(gnn2),
                "--hidden_layer_sizes", "128", "128", "64",
                "--num_heads", "6", "4", "4",
                "--use_max_freq_feat",
                "--max_freq_emb_size", "128",
                "--use_caption",
                "--res_file", str(res2),
            ],
            cwd,
            env,
            out / f"gnn2_{slug}.log",
        )
        if not r2["success"]:
            return r2

    begin_step("combine_gnn", str(final.name))
    r3 = run_script(
        cwd / "generate_final_res.py",
        ["--gnn1_res_file", str(res1), "--gnn2_res_file", str(res2), "--res_file", str(final)],
        cwd,
        env,
        out / f"combine_{slug}.log",
    )
    if not r3["success"]:
        return r3
    end_step("extract_composition", str(final))
    return {
        "success": True,
        "composition_pkl": str(final),
        "gnn1_pkl": str(res1),
        "gnn2_pkl": str(res2),
        "error": None,
    }
