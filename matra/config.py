"""Paths and environment configuration. No personal /home paths."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import List, Optional, Tuple


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent
JOURNALS_FILE = PACKAGE_DIR / "data" / "journals.json"


def _split_env(name: str) -> List[str]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def _read_keys_file(path: Path) -> List[str]:
    keys = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            keys.append(line)
    return keys


def default_date_range(years: int = 5) -> Tuple[str, str]:
    """Return (start_yyyy-mm, end_yyyy-mm) covering the last `years` years."""
    today = date.today()
    start_year = today.year - years
    return f"{start_year:04d}-{today.month:02d}", f"{today.year:04d}-{today.month:02d}"


def yearly_chunks(start_date: str, end_date: str) -> List[Tuple[str, str]]:
    """Split a YYYY-MM range into year-sized chunks for Crossref paging."""
    sy, sm = [int(x) for x in start_date.split("-")[:2]]
    ey, em = [int(x) for x in end_date.split("-")[:2]]
    if (sy, sm) >= (ey, em):
        return [(start_date, end_date)]
    chunks = []
    year = sy
    month = sm
    while year < ey:
        start = f"{year:04d}-{month:02d}"
        chunks.append((start, f"{year + 1:04d}-01"))
        year += 1
        month = 1
    last_start = f"{ey:04d}-01" if ey > sy else start_date
    chunks.append((last_start, end_date))
    return [(a, b) for a, b in chunks if a < b] or [(start_date, end_date)]


def load_default_issns() -> List[str]:
    with open(JOURNALS_FILE, encoding="utf-8") as f:
        return [row["issn"] for row in json.load(f)]


def slugify(text: str) -> str:
    parts = "".join(c if c.isalnum() or c in " -_" else " " for c in text.lower()).split()
    return "_".join(parts) or "query"


@dataclass
class Config:
    email: str = field(default_factory=lambda: os.getenv("CROSSREF_EMAIL", ""))
    api_keys: List[str] = field(default_factory=list)
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("MATRA_DATA_DIR", "./matra_data")).resolve())
    models_dir: Path = field(default_factory=lambda: Path(os.getenv("MATRA_MODELS_DIR", str(REPO_DIR / "models"))).resolve())
    matskraft_dir: Path = field(default_factory=lambda: Path(os.getenv("MATRA_MATSKRAFT_DIR", str(REPO_DIR / "MatSKRAFT"))).resolve())
    llm_base_url: str = field(default_factory=lambda: os.getenv("MATRA_LLM_BASE_URL", "").rstrip("/"))
    llm_model: str = field(default_factory=lambda: os.getenv("MATRA_LLM_MODEL", "llama3-8b-instruct"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("MATRA_LLM_API_KEY", "EMPTY"))
    extract_python: str = field(default_factory=lambda: os.getenv(
        "MATRA_EXTRACT_PYTHON",
        "/scratch4/mshiel10/mzaki4/envs/matskraft/bin/python"
        if Path("/scratch4/mshiel10/mzaki4/envs/matskraft/bin/python").is_file()
        else "",
    ))
    cuda_device: str = field(default_factory=lambda: os.getenv("MATRA_CUDA_DEVICE", "0"))
    n_workers_search: int = field(default_factory=lambda: int(os.getenv("N_WORKERS_SEARCH", "1")))
    crossref_delay: float = field(default_factory=lambda: float(os.getenv("CROSSREF_DELAY", "2")))
    n_workers_download: int = field(default_factory=lambda: int(os.getenv("N_WORKERS_DOWNLOAD", "20")))
    n_workers_xml: int = field(default_factory=lambda: int(
        os.getenv("N_WORKERS_XML")
        or os.getenv("SLURM_CPUS_PER_TASK")
        or "8"
    ))
    crossref_api_base: str = "https://api.crossref.org/works?query="
    elsevier_api_base: str = "https://api.elsevier.com/content/article/doi/"
    max_rows: int = 1000

    def __post_init__(self):
        if not self.api_keys:
            env_keys = _split_env("ELSEVIER_API_KEYS")
            keys_file = os.getenv("ELSEVIER_KEYS_FILE", "")
            repo_keys = REPO_DIR / "keys.txt"
            if env_keys:
                self.api_keys = env_keys
            elif keys_file and Path(keys_file).is_file():
                self.api_keys = _read_keys_file(Path(keys_file))
            elif repo_keys.is_file():
                self.api_keys = _read_keys_file(repo_keys)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "master.db"

    @property
    def cache_dir(self) -> Path:
        env = os.getenv("MATRA_CACHE_DIR", "").strip()
        if env:
            return Path(env).resolve()
        cerie = Path("/scratch16/mshiel10/mzaki4/cerie/.cache")
        if cerie.is_dir():
            return cerie
        return self.data_dir / ".cache"

    def matscibert_dir(self) -> Path:
        env = os.getenv("MATRA_MATSCIBERT", "").strip()
        if env:
            return Path(env)
        local = self.models_dir / "matscibert"
        if (local / "config.json").is_file():
            return local
        return Path("m3rg-iitd/matscibert")

    @property
    def composition_dir(self) -> Path:
        return self.matskraft_dir / "Matskraft_composition" / "code" / "inference"

    @property
    def property_dir(self) -> Path:
        return self.matskraft_dir / "Matskraft_property" / "code"

    @property
    def preprocess_dir(self) -> Path:
        return self.matskraft_dir / "downloading_and_preprocessing"

    def gnn1_model(self) -> Path:
        return self.models_dir / "model_gnn1_discomat_1.bin"

    def gnn2_model(self) -> Path:
        return self.models_dir / "model_gnn2_discomat_0.bin"

    def property_model(self) -> Path:
        for name in ("best_model_2.bin", "pegamat_2.bin"):
            path = self.models_dir / name
            if path.is_file():
                return path
        return self.models_dir / "best_model_2.bin"

    def query_dir(self, slug: str) -> Path:
        return self.data_dir / "runs" / slug

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)


_CONFIG: Optional[Config] = None


def get_config() -> Config:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = Config()
        _CONFIG.ensure_dirs()
    return _CONFIG


def set_config(config: Config) -> Config:
    global _CONFIG
    config.ensure_dirs()
    _CONFIG = config
    return _CONFIG
