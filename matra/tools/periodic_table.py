"""Periodic table heatmaps from a MatRA composition-property CSV.

Each input row is a composition (and optional property) extracted by MatRA.
Rows with no composition are dropped. Optional filters keep only a material
family (for example carbides) and/or a named property. By default each
distinct composition is counted once, so a tile is how many extracted
materials contain that element. Pass row_wise=True to count every CSV row
instead. The tool writes:

- a filtered copy of the raw CSV
- an element-count CSV used by the plotter (symbol, count; no header)
- HTML (standalone SVG) and PNG periodic tables
"""

from __future__ import annotations

import ast
import logging
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import get_config, slugify
from ..registry import tool

logger = logging.getLogger(__name__)

# atomic number, symbol, period, IUPAC group. F-block is remapped for display in save_png.
_ELEMENT_ROWS = [
    (1, "H", 1, 1), (2, "He", 1, 18),
    (3, "Li", 2, 1), (4, "Be", 2, 2), (5, "B", 2, 13), (6, "C", 2, 14),
    (7, "N", 2, 15), (8, "O", 2, 16), (9, "F", 2, 17), (10, "Ne", 2, 18),
    (11, "Na", 3, 1), (12, "Mg", 3, 2), (13, "Al", 3, 13), (14, "Si", 3, 14),
    (15, "P", 3, 15), (16, "S", 3, 16), (17, "Cl", 3, 17), (18, "Ar", 3, 18),
    (19, "K", 4, 1), (20, "Ca", 4, 2), (21, "Sc", 4, 3), (22, "Ti", 4, 4),
    (23, "V", 4, 5), (24, "Cr", 4, 6), (25, "Mn", 4, 7), (26, "Fe", 4, 8),
    (27, "Co", 4, 9), (28, "Ni", 4, 10), (29, "Cu", 4, 11), (30, "Zn", 4, 12),
    (31, "Ga", 4, 13), (32, "Ge", 4, 14), (33, "As", 4, 15), (34, "Se", 4, 16),
    (35, "Br", 4, 17), (36, "Kr", 4, 18),
    (37, "Rb", 5, 1), (38, "Sr", 5, 2), (39, "Y", 5, 3), (40, "Zr", 5, 4),
    (41, "Nb", 5, 5), (42, "Mo", 5, 6), (43, "Tc", 5, 7), (44, "Ru", 5, 8),
    (45, "Rh", 5, 9), (46, "Pd", 5, 10), (47, "Ag", 5, 11), (48, "Cd", 5, 12),
    (49, "In", 5, 13), (50, "Sn", 5, 14), (51, "Sb", 5, 15), (52, "Te", 5, 16),
    (53, "I", 5, 17), (54, "Xe", 5, 18),
    (55, "Cs", 6, 1), (56, "Ba", 6, 2),
    (57, "La", 6, 3), (58, "Ce", 6, 3), (59, "Pr", 6, 3), (60, "Nd", 6, 3),
    (61, "Pm", 6, 3), (62, "Sm", 6, 3), (63, "Eu", 6, 3), (64, "Gd", 6, 3),
    (65, "Tb", 6, 3), (66, "Dy", 6, 3), (67, "Ho", 6, 3), (68, "Er", 6, 3),
    (69, "Tm", 6, 3), (70, "Yb", 6, 3), (71, "Lu", 6, 3),
    (72, "Hf", 6, 4), (73, "Ta", 6, 5), (74, "W", 6, 6), (75, "Re", 6, 7),
    (76, "Os", 6, 8), (77, "Ir", 6, 9), (78, "Pt", 6, 10), (79, "Au", 6, 11),
    (80, "Hg", 6, 12), (81, "Tl", 6, 13), (82, "Pb", 6, 14), (83, "Bi", 6, 15),
    (84, "Po", 6, 16), (85, "At", 6, 17), (86, "Rn", 6, 18),
    (87, "Fr", 7, 1), (88, "Ra", 7, 2),
    (89, "Ac", 7, 3), (90, "Th", 7, 3), (91, "Pa", 7, 3), (92, "U", 7, 3),
    (93, "Np", 7, 3), (94, "Pu", 7, 3), (95, "Am", 7, 3), (96, "Cm", 7, 3),
    (97, "Bk", 7, 3), (98, "Cf", 7, 3), (99, "Es", 7, 3), (100, "Fm", 7, 3),
    (101, "Md", 7, 3), (102, "No", 7, 3), (103, "Lr", 7, 3),
    (104, "Rf", 7, 4), (105, "Db", 7, 5), (106, "Sg", 7, 6), (107, "Bh", 7, 7),
    (108, "Hs", 7, 8), (109, "Mt", 7, 9), (110, "Ds", 7, 10), (111, "Rg", 7, 11),
    (112, "Cn", 7, 12), (113, "Nh", 7, 13), (114, "Fl", 7, 14), (115, "Mc", 7, 15),
    (116, "Lv", 7, 16), (117, "Ts", 7, 17), (118, "Og", 7, 18),
]
_ELEMENTS = pd.DataFrame(_ELEMENT_ROWS, columns=["atomic number", "symbol", "period", "group"])
_SYMBOL_LOOKUP = {str(sym).lower(): str(sym) for sym in _ELEMENTS["symbol"]}
ELEMENT_SYMBOLS = set(_SYMBOL_LOOKUP.values())

DEFAULT_CMAP = "RdPu"

MATERIAL_CLASSES: Dict[str, str] = {
    "carbide": "C",
    "carbides": "C",
    "oxide": "O",
    "oxides": "O",
    "nitride": "N",
    "nitrides": "N",
    "boride": "B",
    "borides": "B",
    "silicide": "Si",
    "silicides": "Si",
    "hydride": "H",
    "hydrides": "H",
    "phosphide": "P",
    "phosphides": "P",
    "sulfide": "S",
    "sulphide": "S",
    "sulfides": "S",
    "sulphides": "S",
}

COMPOSITION_COLUMNS = ("Composition", "composition", "comp")
PROPERTY_COLUMNS = ("Property", "property", "prop")


def _canonical_symbol(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return _SYMBOL_LOOKUP.get(text.lower())


def parse_composition_entries(value) -> Optional[List[Tuple[str, Optional[float]]]]:
    """Return [(symbol, amount), ...] with unique symbols, or None if empty/invalid."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (list, tuple)):
        comp = value
    else:
        text = str(value).strip()
        if text == "" or text.lower() in {"nan", "none", "()"}:
            return None
        try:
            comp = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return None
    if not isinstance(comp, (list, tuple)) or len(comp) == 0:
        return None
    amounts: Dict[str, Optional[float]] = {}
    order: List[str] = []
    for item in comp:
        if not item:
            continue
        raw = item[0] if isinstance(item, (list, tuple)) else item
        symbol = _canonical_symbol(raw)
        if not symbol:
            continue
        amount = None
        if isinstance(item, (list, tuple)) and len(item) > 1 and item[1] is not None:
            try:
                amount = float(item[1])
            except (TypeError, ValueError):
                amount = None
        if symbol not in amounts:
            order.append(symbol)
            amounts[symbol] = amount
        elif amount is not None:
            amounts[symbol] = (amounts[symbol] or 0.0) + amount
    if not order:
        return None
    return [(symbol, amounts[symbol]) for symbol in order]


def composition_key(entries: Sequence[Tuple[str, Optional[float]]]) -> Tuple[Tuple[str, Optional[float]], ...]:
    """Stable identity for a composition: sorted (element, rounded amount)."""
    pairs = []
    for symbol, amount in entries:
        if amount is None:
            pairs.append((symbol, None))
        else:
            pairs.append((symbol, round(float(amount), 6)))
    return tuple(sorted(pairs))


def parse_composition(value) -> Optional[List[str]]:
    """Return unique canonical element symbols, or None if the cell is empty/invalid."""
    entries = parse_composition_entries(value)
    if not entries:
        return None
    return [symbol for symbol, _ in entries]


def parse_property(value) -> Optional[Tuple[str, object, object]]:
    """Return (name, numeric_or_raw, unit) or None."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (list, tuple)):
        prop = value
    else:
        text = str(value).strip()
        if text == "" or text.lower() in {"nan", "none", "()"}:
            return None
        try:
            prop = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return None
    if not isinstance(prop, (list, tuple)) or len(prop) == 0:
        return None
    name = str(prop[0]).strip() if prop[0] is not None else ""
    if not name:
        return None
    number = prop[1] if len(prop) > 1 else None
    unit = prop[2] if len(prop) > 2 else None
    return name, number, unit


def _pick_column(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    lookup = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name in df.columns:
            return name
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None


def _resolve_csv(csv_path: Optional[str], slug: Optional[str]) -> Path:
    if csv_path:
        path = Path(csv_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"CSV not found: {path}")
        return path
    if not slug:
        raise ValueError("Provide csv_path or slug")
    cfg = get_config()
    run_dir = cfg.query_dir(slug)
    preferred = run_dir / f"{slug}_composition_property.csv"
    if preferred.is_file():
        return preferred
    matches = sorted(run_dir.glob("*composition_property*.csv"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"No composition-property CSV under {run_dir}. Pass csv_path explicitly."
    )


def _normalize_class(material_class: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    if not material_class or not str(material_class).strip():
        return None, None
    key = str(material_class).strip().lower()
    if key not in MATERIAL_CLASSES:
        allowed = ", ".join(sorted(MATERIAL_CLASSES))
        raise ValueError(f"Unknown material_class {material_class!r}. Use one of: {allowed}.")
    anion = MATERIAL_CLASSES[key]
    label = key.rstrip("s")
    if label == "sulphide":
        label = "sulfide"
    return anion, label


def _property_matches(name: Optional[str], needle: Optional[str]) -> bool:
    if not needle or not str(needle).strip():
        return True
    if not name:
        return False
    return str(needle).strip().lower() in name.lower()


def _output_stem(
    csv_path: Path,
    slug: Optional[str],
    class_label: Optional[str],
    property_name: Optional[str],
    row_wise: bool = False,
) -> str:
    parts = [slugify(slug) if slug else slugify(csv_path.stem)]
    if class_label:
        parts.append(class_label)
    if property_name and str(property_name).strip():
        parts.append(slugify(property_name))
    if row_wise:
        parts.append("rowwise")
    return "_".join(p for p in parts if p)


def _cbar_label(class_label: Optional[str], property_name: Optional[str], row_wise: bool = False) -> str:
    unit = "Rows" if row_wise else "Unique compositions"
    if class_label and property_name:
        return f"{unit}: {class_label}s with {property_name}"
    if class_label:
        return f"{unit}: {class_label}s containing element"
    if property_name:
        return f"{unit} with {property_name}"
    return f"{unit} containing element"


def _hex_color(color) -> str:
    if isinstance(color, str):
        return color
    r, g, b = (int(round(c * 255)) for c in color[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def _display_table() -> pd.DataFrame:
    table = _ELEMENTS.copy()
    table["group"] = pd.to_numeric(table["group"], errors="coerce")
    table["period"] = pd.to_numeric(table["period"], errors="coerce")
    lanthanide = table["atomic number"].between(57, 71)
    actinide = table["atomic number"].between(89, 103)
    table.loc[lanthanide, "period"] = 9
    table.loc[lanthanide, "group"] = table.loc[lanthanide, "atomic number"] - 57 + 4
    table.loc[actinide, "period"] = 10
    table.loc[actinide, "group"] = table.loc[actinide, "atomic number"] - 89 + 4
    return table.dropna(subset=["group", "period"])


def _color_norm(counts: Dict[str, int], cmap: str, log_scale: bool):
    present = np.array([v for v in counts.values() if v > 0], dtype=float)
    if present.size == 0:
        raise ValueError("No positive element counts to plot")
    vmin, vmax = float(present.min()), float(present.max())
    use_log = log_scale and vmin > 0 and vmax > vmin
    if use_log:
        from matplotlib.colors import LogNorm

        norm = LogNorm(vmin=vmin, vmax=vmax)
    else:
        from matplotlib.colors import Normalize

        if vmax <= vmin:
            low = 0.0 if vmin > 0 else vmin - 1.0
            norm = Normalize(vmin=low, vmax=vmin)
        else:
            norm = Normalize(vmin=vmin, vmax=vmax)
    return plt.get_cmap(cmap), norm, use_log, float(norm.vmin), float(norm.vmax)


def _cells(counts: Dict[str, int], color_map, norm) -> list:
    cells = []
    for _, row in _display_table().iterrows():
        value = counts.get(row["symbol"])
        if value and value > 0:
            color = color_map(norm(value))
            count_label = f"{int(value):,}"
        else:
            color = (0.816, 0.816, 0.816, 1.0)
            count_label = ""
        luminance = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
        cells.append(
            {
                "symbol": row["symbol"],
                "number": int(row["atomic number"]),
                "group": float(row["group"]),
                "period": float(row["period"]),
                "value": value,
                "color": color,
                "hex": _hex_color(color),
                "count_label": count_label,
                "ink": "black" if luminance > 0.55 else "white",
            }
        )
    return cells


def save_png(
    counts: Dict[str, int],
    output_path: Path,
    cmap: str = DEFAULT_CMAP,
    log_scale: bool = True,
    cbar_label: str = "Compositions containing element",
) -> None:
    """Static image that opens without a browser or network."""
    color_map, norm, _, _, _ = _color_norm(counts, cmap, log_scale)
    fig, ax = plt.subplots(figsize=(16, 9))
    for cell in _cells(counts, color_map, norm):
        x, y = cell["group"], -cell["period"]
        ax.add_patch(
            plt.Rectangle((x - 0.48, y - 0.48), 0.96, 0.96, facecolor=cell["color"], edgecolor="white", linewidth=0.6)
        )
        symbol_y = y + (0.12 if cell["count_label"] else 0)
        ax.text(x, symbol_y, cell["symbol"], ha="center", va="center", fontsize=14, color=cell["ink"], fontweight="medium")
        if cell["count_label"]:
            ax.text(x, y - 0.22, cell["count_label"], ha="center", va="center", fontsize=9, color=cell["ink"])

    ax.set_xlim(0.4, 18.6)
    ax.set_ylim(-10.7, -0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=color_map)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.02, pad=0.01)
    cbar.set_label(cbar_label, fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_html(
    counts: Dict[str, int],
    output_path: Path,
    cmap: str = DEFAULT_CMAP,
    log_scale: bool = True,
    cbar_label: str = "Compositions containing element",
    title: str = "Periodic table",
) -> None:
    """Standalone HTML/SVG periodic table; no Bokeh required."""
    from html import escape

    color_map, norm, use_log, vmin, vmax = _color_norm(counts, cmap, log_scale)
    cell = 56
    pad = 18
    gap_after = 7
    width = pad + 18 * cell + 140
    height = pad + 10 * cell + pad
    tiles = []
    for item in _cells(counts, color_map, norm):
        x = pad + (item["group"] - 1) * cell
        y = pad + (item["period"] - 1) * cell
        if item["period"] > gap_after:
            y += 12
        label_y = 22 if item["count_label"] else 30
        count_svg = (
            f'<text x="{cell/2:.1f}" y="42" text-anchor="middle" fill="{item["ink"]}" font-size="11">{escape(item["count_label"])}</text>'
            if item["count_label"]
            else ""
        )
        tiles.append(
            f'<g transform="translate({x:.1f},{y:.1f})">'
            f'<rect width="{cell-4}" height="{cell-4}" rx="4" fill="{item["hex"]}" stroke="#fff"/>'
            f'<text x="6" y="14" fill="{item["ink"]}" font-size="10" opacity="0.85">{item["number"]}</text>'
            f'<text x="{cell/2:.1f}" y="{label_y}" text-anchor="middle" fill="{item["ink"]}" font-size="16" font-weight="600">{escape(item["symbol"])}</text>'
            f"{count_svg}</g>"
        )

    stops = []
    for frac in np.linspace(0, 1, 16):
        value = vmin * (vmax / vmin) ** frac if use_log else vmin + frac * (vmax - vmin)
        stops.append(f'<stop offset="{frac*100:.1f}%" stop-color="{_hex_color(color_map(norm(value)))}"/>')
    if use_log:
        ticks = []
        start = int(np.floor(np.log10(vmin)))
        end = int(np.floor(np.log10(vmax)))
        ticks = [10 ** k for k in range(start, end + 1) if vmin <= 10 ** k <= vmax]
        if vmax not in ticks:
            ticks.append(vmax)
    else:
        ticks = [vmin, vmax]
    cbar_x = pad + 18 * cell + 16
    cbar_y = pad
    cbar_h = 7 * cell
    tick_svg = []
    for tick in ticks:
        frac = (np.log(tick) - np.log(vmin)) / (np.log(vmax) - np.log(vmin)) if use_log else (tick - vmin) / (vmax - vmin or 1)
        ty = cbar_y + cbar_h * (1 - frac)
        label = f"{int(tick):,}" if tick >= 1 else f"{tick:g}"
        tick_svg.append(
            f'<line x1="{cbar_x+18}" y1="{ty:.1f}" x2="{cbar_x+24}" y2="{ty:.1f}" stroke="#333"/>'
            f'<text x="{cbar_x+28}" y="{ty+4:.1f}" font-size="11" fill="#333">{label}</text>'
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "<!DOCTYPE html>\n<html lang='en'><head><meta charset='utf-8'/>"
        f"<title>{escape(title)}</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:24px;background:#fff;color:#222}"
        "svg{max-width:100%;height:auto}</style></head><body>"
        f"<h1 style='font-size:20px;font-weight:600'>{escape(title)}</h1>"
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width:.0f} {height:.0f}' width='{width:.0f}' height='{height:.0f}'>"
        f"{''.join(tiles)}"
        f"<defs><linearGradient id='cbar' x1='0' y1='1' x2='0' y2='0'>{''.join(stops)}</linearGradient></defs>"
        f"<rect x='{cbar_x}' y='{cbar_y}' width='18' height='{cbar_h}' fill='url(#cbar)' stroke='#999'/>"
        f"{''.join(tick_svg)}"
        f"<text x='{cbar_x+9}' y='{cbar_y+cbar_h+28}' text-anchor='middle' font-size='11' fill='#333'>count</text>"
        "</svg></body></html>\n",
        encoding="utf-8",
    )


def _filter_frame(
    df: pd.DataFrame,
    comp_col: str,
    prop_col: Optional[str],
    required_elements: Iterable[str],
    exclude_elements: Iterable[str],
    property_name: Optional[str],
    row_wise: bool = False,
) -> Tuple[pd.DataFrame, List, Counter, List[str], int]:
    required = {el for el in required_elements if el}
    excluded = {el for el in exclude_elements if el}
    parsed_comp = df[comp_col].map(parse_composition_entries)
    parsed_prop = df[prop_col].map(parse_property) if prop_col else pd.Series([None] * len(df), index=df.index)

    available_properties: List[str] = []
    seen_props = set()
    keep_idx = []
    counts: Counter = Counter()
    seen_keys = set()
    for idx, entries in parsed_comp.items():
        prop = parsed_prop.loc[idx]
        prop_name = prop[0] if prop else None
        if prop_name and prop_name not in seen_props:
            seen_props.add(prop_name)
            available_properties.append(prop_name)
        if not entries:
            continue
        symbols = [symbol for symbol, _ in entries]
        symbol_set = set(symbols)
        if required and not required.issubset(symbol_set):
            continue
        if excluded and symbol_set.intersection(excluded):
            continue
        if not _property_matches(prop_name, property_name):
            continue
        keep_idx.append(idx)
        if row_wise:
            counts.update(symbols)
        else:
            key = composition_key(entries)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            counts.update(symbols)

    filtered = df.loc[keep_idx].copy()
    available_properties.sort(key=str.lower)
    n_compositions = len(keep_idx) if row_wise else len(seen_keys)
    return filtered, keep_idx, counts, available_properties, n_compositions


@tool(
    name="plot_periodic_table",
    description=(
        "Filter a MatRA composition-property CSV and plot element frequency on the periodic table. "
        "By default each distinct composition is counted once (how many materials contain the element). "
        "Set row_wise=true to count every CSV/property row instead. "
        "Optional filters: material_class (carbide, oxide, nitride, boride, silicide) and property_name "
        "(substring match, e.g. hardness or Fracture toughness). Writes filtered CSV, counts CSV, HTML, and PNG."
    ),
    parameters={
        "type": "object",
        "properties": {
            "csv_path": {
                "type": "string",
                "description": "Path to the MatRA composition-property CSV. Optional if slug is given.",
            },
            "slug": {
                "type": "string",
                "description": "Run slug; used to find {slug}_composition_property.csv under MATRA_DATA_DIR.",
            },
            "material_class": {
                "type": "string",
                "description": "Keep compositions that contain the family anion: carbide (C), oxide (O), nitride (N), boride (B), silicide (Si), hydride (H), phosphide (P), sulfide (S).",
            },
            "property_name": {
                "type": "string",
                "description": "Keep rows whose Property name contains this text (case-insensitive), e.g. hardness, Fracture toughness, Density.",
            },
            "must_contain": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Element symbols that must all be present (in addition to material_class).",
            },
            "exclude_elements": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Drop rows whose composition contains any of these symbols, e.g. [\"O\"] for oxygen-free carbides.",
            },
            "output_dir": {
                "type": "string",
                "description": "Directory for outputs. Default: <csv directory>/periodic_table",
            },
            "cmap": {
                "type": "string",
                "description": "Matplotlib colormap name. Default RdPu.",
            },
            "log_scale": {
                "type": "boolean",
                "description": "Logarithmic color scale. Default true.",
            },
            "row_wise": {
                "type": "boolean",
                "description": "If true, count every CSV row (property mentions). Default false: count each distinct composition once.",
            },
        },
        "required": [],
    },
)
def plot_periodic_table(
    csv_path: Optional[str] = None,
    slug: Optional[str] = None,
    material_class: Optional[str] = None,
    property_name: Optional[str] = None,
    must_contain: Optional[List[str]] = None,
    exclude_elements: Optional[List[str]] = None,
    output_dir: Optional[str] = None,
    cmap: Optional[str] = None,
    log_scale: bool = True,
    row_wise: bool = False,
) -> dict:
    if not csv_path and not slug:
        return {"success": False, "error": "Provide csv_path or slug"}
    try:
        source = _resolve_csv(csv_path, slug)
        anion, class_label = _normalize_class(material_class)
    except (FileNotFoundError, ValueError) as exc:
        return {"success": False, "error": str(exc)}

    try:
        property_name = property_name.strip() if property_name and str(property_name).strip() else None
        cmap = cmap or DEFAULT_CMAP
        required = []
        if anion:
            required.append(anion)
        for symbol in must_contain or []:
            canon = _canonical_symbol(symbol)
            if not canon:
                return {"success": False, "error": f"Unknown element in must_contain: {symbol}"}
            required.append(canon)
        excluded = []
        for symbol in exclude_elements or []:
            canon = _canonical_symbol(symbol)
            if not canon:
                return {"success": False, "error": f"Unknown element in exclude_elements: {symbol}"}
            excluded.append(canon)

        df = pd.read_csv(source)
        comp_col = _pick_column(df, COMPOSITION_COLUMNS)
        if not comp_col:
            return {
                "success": False,
                "error": f"No Composition column in {source}. Columns: {list(df.columns)}",
            }
        prop_col = _pick_column(df, PROPERTY_COLUMNS)
        if property_name and not prop_col:
            return {
                "success": False,
                "error": f"property_name was set but no Property column in {source}. Columns: {list(df.columns)}",
            }

        filtered, _, counts, available_properties, n_compositions = _filter_frame(
            df,
            comp_col,
            prop_col,
            required,
            excluded,
            property_name,
            row_wise=bool(row_wise),
        )
        if filtered.empty or not counts:
            hint = ""
            if property_name and available_properties:
                hint = f" Available properties: {available_properties}"
            elif property_name:
                hint = " No property names were found in the CSV."
            return {
                "success": False,
                "error": f"No rows left after filtering.{hint}",
                "n_rows_in": int(len(df)),
                "n_rows_used": 0,
                "n_compositions": 0,
                "available_properties": available_properties,
                "filters": {
                    "material_class": class_label,
                    "property_name": property_name,
                    "must_contain": required,
                    "exclude_elements": excluded,
                    "row_wise": bool(row_wise),
                },
            }

        out_dir = Path(output_dir).expanduser().resolve() if output_dir else source.parent / "periodic_table"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = _output_stem(source, slug, class_label, property_name, row_wise=bool(row_wise))
        counts_csv = out_dir / f"{stem}_counts.csv"
        filtered_csv = out_dir / f"{stem}_filtered.csv"
        html_path = out_dir / f"{stem}.html"
        png_path = out_dir / f"{stem}.png"

        rows = sorted(counts.items(), key=lambda pair: pair[0])
        pd.DataFrame(rows).to_csv(counts_csv, header=False, index=False)
        filtered.to_csv(filtered_csv, index=False)

        label = _cbar_label(class_label, property_name, row_wise=bool(row_wise))
        present_min = min(counts.values())
        present_max = max(counts.values())
        use_log = bool(log_scale) and present_min > 0 and present_max > present_min
        title = label
        save_png(counts, png_path, cmap=cmap, log_scale=use_log, cbar_label=label)
        save_html(counts, html_path, cmap=cmap, log_scale=use_log, cbar_label=label, title=title)
        return {
            "success": True,
            "csv_path": str(source),
            "filtered_csv": str(filtered_csv),
            "counts_csv": str(counts_csv),
            "html_path": str(html_path),
            "png_path": str(png_path),
            "n_rows_in": int(len(df)),
            "n_rows_used": int(len(filtered)),
            "n_compositions": int(n_compositions),
            "count_mode": "row" if row_wise else "unique_composition",
            "n_elements": int(len(counts)),
            "counts": dict(sorted(counts.items())),
            "available_properties": available_properties,
            "filters": {
                "material_class": class_label,
                "property_name": property_name,
                "must_contain": required,
                "exclude_elements": excluded,
                "row_wise": bool(row_wise),
            },
            "error": None,
        }
    except Exception as exc:
        logger.exception("plot_periodic_table failed")
        return {"success": False, "error": str(exc)}
