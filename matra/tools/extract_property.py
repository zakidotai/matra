"""Run MatSKRAFT property GNN."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..config import get_config
from ..progress import begin_step, end_step
from ..registry import tool
from ..run_cmd import extract_env, run_script
from .caption_limit import sanitize_infer_captions, trimmed_log_path


@tool(
    name="extract_property",
    description="Run the property GNN on infer_table_data and write property_{slug}.pkl. Requires GPU and model weights.",
    parameters={
        "type": "object",
        "properties": {
            "data_file": {"type": "string", "description": "infer_table_data pickle"},
            "slug": {"type": "string"},
            "out_dir": {"type": "string"},
            "force": {"type": "boolean", "description": "Rerun GNN even if property pickle already exists"},
        },
        "required": ["data_file", "slug"],
    },
)
def extract_property(data_file: str, slug: str, out_dir: Optional[str] = None, force: bool = False) -> dict:
    cfg = get_config()
    data_file = str(Path(data_file).resolve())
    out = Path(out_dir) if out_dir else cfg.query_dir(slug) / "pkls"
    out.mkdir(parents=True, exist_ok=True)
    table_dir = Path(data_file).parent
    text_pkl = table_dir / f"inference_paper_text_{slug}.pkl"
    if not text_pkl.is_file():
        text_pkl = table_dir / "inference_paper_text_test.pkl"
    env = extract_env(table_dir, text_pkl if text_pkl.is_file() else None)
    env["COMP_DATA_PATH"] = data_file
    env["MATRA_PROPERTY_MODEL"] = str(cfg.property_model())

    log_path = trimmed_log_path(cfg.query_dir(slug), slug)
    begin_step("truncate_captions", str(log_path.name))
    trimmed = sanitize_infer_captions(data_file, str(log_path))
    end_step("truncate_captions", f"{trimmed.get('n_trimmed', 0)} captions")

    model = cfg.property_model()
    if not model.is_file():
        return {
            "success": False,
            "error": f"Missing property weights in {cfg.models_dir}. Run scripts/fetch_models.sh",
        }

    res_file = out / f"property_{slug}.pkl"
    if not force and res_file.is_file() and res_file.stat().st_size > 0:
        begin_step("extract_property", "skipped (property pickle already on disk)")
        end_step("extract_property", "skipped")
        return {"success": True, "property_pkl": str(res_file), "skipped": True, "error": None}

    cwd = cfg.property_dir
    variant = model.stem
    begin_step("property_gnn", variant)
    r = run_script(
        cwd / "test_inferencing.py",
        [
            "--seeds", "2",
            "--alphas", "0.75",
            "--hidden_layer_sizes", "2048", "1024",
            "--num_heads", "4", "4",
            "--lr", "5e-5",
            "--lm_lr", "1e-5",
            "--add_constraint",
            "--use_caption",
            "--c_loss_lambda", "50.0",
            "--model_variant", variant,
            "--res_file", str(res_file),
        ],
        cwd,
        env,
        out / f"property_{slug}.log",
    )
    if not r["success"]:
        return r
    end_step("extract_property", str(res_file))
    return {"success": True, "property_pkl": str(res_file), "error": None}
