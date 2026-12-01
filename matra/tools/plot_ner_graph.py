"""Browser knowledge graph from MatSciBERT abstract NER.

Nodes are entity strings. Two entities that co-occur in the same abstract
are linked by the sorted pair of their tags (glass/MAT + Tg/PRO -> MAT_PRO).
Edge weight is how often that same entity pair appears with that same link
across the corpus.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

from ..config import get_config
from ..ner import ENTITY_TYPES
from ..progress import begin_step, end_step
from ..registry import tool

logger = logging.getLogger(__name__)

TYPE_LABELS = {
    "MAT": "Material",
    "PRO": "Property",
    "APL": "Application",
    "CMT": "Characterization",
    "DSC": "Descriptor",
    "SMT": "Synthesis",
    "SPL": "Phase / sample",
}

TYPE_COLORS = {
    "MAT": "#2a6f97",
    "PRO": "#c44536",
    "APL": "#6a994e",
    "CMT": "#bc6c25",
    "DSC": "#7b2cbf",
    "SMT": "#0077b6",
    "SPL": "#9a031e",
}


_PUNCT = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-_/][a-z0-9]+)*", re.I)
_STEMMER = None
_LEMMATIZER = None


def _ensure_nltk():
    global _STEMMER, _LEMMATIZER
    if _STEMMER is not None:
        return
    import nltk
    from nltk.stem import PorterStemmer, WordNetLemmatizer

    for pkg in ("wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)
    _LEMMATIZER = WordNetLemmatizer()
    _STEMMER = PorterStemmer()


def _clean_display(text: str) -> str:
    return " ".join(str(text).split()).strip(".,;:()[]\"'").lower()


def _lemma_stem_token(tok: str) -> str:
    _ensure_nltk()
    if any(c.isdigit() for c in tok) or len(tok) <= 2:
        return tok
    noun = _LEMMATIZER.lemmatize(tok, "n")
    verb = _LEMMATIZER.lemmatize(tok, "v")
    lemma = noun if noun != tok else verb
    return _STEMMER.stem(lemma)


def _norm_entity(text: str) -> str:
    """Lowercase, lemmatize, then Porter-stem so alloys/alloy share a node."""
    display = _clean_display(text)
    if not display:
        return ""
    parts = []
    for raw in _TOKEN.findall(display):
        tok = raw.lower()
        if tok:
            parts.append(_lemma_stem_token(tok))
    return " ".join(parts) if parts else display


def _parse_entities(raw) -> Dict[str, List[str]]:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return {}
    if isinstance(raw, dict):
        return raw
    text = str(raw).strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _paper_mentions(entities: Dict[str, List[str]]) -> List[Tuple[str, str, str]]:
    """Unique (norm, display, type) mentions in one abstract."""
    seen = set()
    out = []
    for etype, values in entities.items():
        tag = str(etype).upper()
        if tag not in TYPE_LABELS:
            continue
        if not isinstance(values, (list, tuple)):
            values = [values]
        for value in values:
            display = _clean_display(value)
            key = _norm_entity(display)
            if not key or (key, tag) in seen:
                continue
            seen.add((key, tag))
            out.append((key, display, tag))
    return out


def build_entity_graph(records: Iterable[dict]) -> Tuple[List[dict], List[dict], dict]:
    node_count: Counter = Counter()
    node_type_count: Dict[str, Counter] = defaultdict(Counter)
    node_display: Dict[str, Counter] = defaultdict(Counter)
    edge_count: Counter = Counter()
    n_papers = 0
    n_with_ents = 0

    for rec in records:
        mentions = _paper_mentions(_parse_entities(rec.get("entities")))
        if not mentions:
            continue
        n_papers += 1
        n_with_ents += 1
        for key, display, tag in mentions:
            node_count[key] += 1
            node_type_count[key][tag] += 1
            node_display[key][display] += 1
        keys_tags = [(key, tag) for key, _, tag in mentions]
        for (k1, t1), (k2, t2) in combinations(keys_tags, 2):
            if k1 == k2:
                continue
            a, b = sorted((k1, k2))
            rel = "_".join(sorted((t1, t2)))
            edge_count[(a, b, rel)] += 1

    nodes = []
    for key, count in node_count.most_common():
        types = node_type_count[key]
        majority = types.most_common(1)[0][0]
        aliases = [a for a, _ in node_display[key].most_common()]
        display = min(aliases, key=lambda a: (len(a), a))
        nodes.append(
            {
                "id": key,
                "label": display,
                "type": majority,
                "types": dict(types),
                "count": int(count),
                "aliases": [a for a, _ in node_display[key].most_common(12)],
            }
        )
    edges = []
    for (a, b, rel), weight in edge_count.most_common():
        edges.append({"source": a, "target": b, "relation": rel, "weight": int(weight)})
    stats = {
        "n_papers_with_entities": n_with_ents,
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "n_relations": len({e["relation"] for e in edges}),
    }
    return nodes, edges, stats


def _trim_graph(
    nodes: List[dict],
    edges: List[dict],
    max_nodes: int,
    min_weight: int,
    max_edges: int = 1500,
) -> Tuple[List[dict], List[dict]]:
    keep_nodes = nodes[: max(1, int(max_nodes))] if max_nodes and max_nodes > 0 else nodes
    keep_ids = {n["id"] for n in keep_nodes}
    kept_edges = [
        e
        for e in edges
        if e["source"] in keep_ids and e["target"] in keep_ids and e["weight"] >= int(min_weight)
    ]
    if max_edges and len(kept_edges) > max_edges:
        kept_edges = kept_edges[: int(max_edges)]
    used = {e["source"] for e in kept_edges} | {e["target"] for e in kept_edges}
    if used:
        keep_nodes = [n for n in keep_nodes if n["id"] in used]
        keep_ids = used
        kept_edges = [e for e in kept_edges if e["source"] in keep_ids and e["target"] in keep_ids]
    return keep_nodes, kept_edges


def _html_page(title: str, payload: dict) -> str:
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    type_legend = "".join(
        f'<label class="type-item"><input type="checkbox" data-type="{t}" checked/>'
        f'<span class="swatch" style="background:{TYPE_COLORS[t]}"></span>{TYPE_LABELS[t]} ({t})</label>'
        for t in ENTITY_TYPES
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{title}</title>
<style>
  :root {{
    --bg: #f4f1ea;
    --panel: #fff;
    --ink: #1d1a16;
    --muted: #6b645b;
    --line: #ddd6cb;
    --accent: #2a6f97;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; height: 100%; background: var(--bg); color: var(--ink);
    font-family: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif; }}
  body {{ display: grid; grid-template-columns: 280px 1fr; }}
  aside {{ background: var(--panel); border-right: 1px solid var(--line); padding: 18px 16px;
    overflow: auto; }}
  h1 {{ font-size: 16px; margin: 0 0 6px; font-weight: 650; }}
  .sub {{ color: var(--muted); font-size: 12px; margin-bottom: 14px; line-height: 1.4; }}
  .stats {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 14px; }}
  .stat {{ background: var(--bg); padding: 8px; border-radius: 6px; }}
  .stat b {{ display: block; font-size: 16px; }}
  .stat span {{ font-size: 11px; color: var(--muted); }}
  label, .type-item {{ display: flex; align-items: center; gap: 8px; font-size: 12px; margin: 4px 0; }}
  .swatch {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; }}
  input[type="range"], input[type="search"] {{ width: 100%; }}
  input[type="search"] {{ padding: 7px 8px; border: 1px solid var(--line); border-radius: 6px; margin: 8px 0 12px; }}
  .hint {{ font-size: 11px; color: var(--muted); margin-top: 12px; line-height: 1.45; }}
  main {{ position: relative; }}
  canvas {{ width: 100%; height: 100%; display: block; background: #faf8f3; }}
  #tooltip {{
    position: absolute; pointer-events: none; background: #1d1a16; color: #fff;
    font-size: 12px; padding: 8px 10px; border-radius: 6px; max-width: 280px;
    display: none; z-index: 2; line-height: 1.35;
  }}
  #selected {{
    position: absolute; right: 16px; top: 16px; width: 280px; background: var(--panel);
    border: 1px solid var(--line); border-radius: 8px; padding: 12px; display: none;
    max-height: 70vh; overflow: auto; font-size: 12px;
  }}
  #selected h2 {{ font-size: 13px; margin: 0 0 6px; }}
  #selected li {{ margin: 3px 0; }}
</style>
</head>
<body>
<aside>
  <h1>{title}</h1>
  <div class="sub">Nodes are entities from abstracts. An edge is the tag pair of two co-occurring entities (MAT + PRO → MAT_PRO). Thickness is corpus frequency of that pair and link.</div>
  <div class="stats">
    <div class="stat"><b id="n-nodes">0</b><span>nodes shown</span></div>
    <div class="stat"><b id="n-edges">0</b><span>edges shown</span></div>
    <div class="stat"><b id="n-papers">0</b><span>papers</span></div>
    <div class="stat"><b id="n-all">0</b><span>edges in corpus</span></div>
  </div>
  <input id="search" type="search" placeholder="Find an entity"/>
  <div class="hint" id="search-status" style="margin-top:0"></div>
  <div>Min link frequency: <b id="wlabel">1</b></div>
  <input id="minw" type="range" min="1" max="10" value="1"/>
  <div style="margin-top:12px">Label font size: <b id="flabel">12</b>px</div>
  <input id="fontsize" type="range" min="8" max="28" value="12"/>
  <div>Node size scale: <b id="nslabel">100</b>%</div>
  <input id="nodescale" type="range" min="40" max="220" value="100"/>
  <div class="hint" style="margin-top:4px">Node area scales with how many abstracts mention that entity.</div>
  <div style="margin-top:12px;font-size:12px;font-weight:650;">Entity types</div>
  {type_legend}
  <div class="hint">Drag to pan. Scroll to zoom. Click a node to pin its neighborhood. Edge labels are tag pairs; stronger co-occurrence draws a thicker line.</div>
</aside>
<main>
  <canvas id="g"></canvas>
  <div id="tooltip"></div>
  <div id="selected"></div>
</main>
<script type="application/json" id="graph-data">{data}</script>
<script>
const payload = JSON.parse(document.getElementById("graph-data").textContent);
const colors = payload.colors;
const canvas = document.getElementById("g");
const ctx = canvas.getContext("2d");
const tooltip = document.getElementById("tooltip");
const selectedBox = document.getElementById("selected");
const search = document.getElementById("search");
const minw = document.getElementById("minw");
const wlabel = document.getElementById("wlabel");
const fontsize = document.getElementById("fontsize");
const flabel = document.getElementById("flabel");
const nodescale = document.getElementById("nodescale");
const nslabel = document.getElementById("nslabel");
const typeBoxes = [...document.querySelectorAll("input[data-type]")];
const maxCount = Math.max(1, ...payload.nodes.map(n => n.count));

let nodes = [];
let edges = [];
let transform = {{ x: 0, y: 0, k: 1 }};
let drag = null;
let hover = null;
let pinned = null;
let running = true;

function resize() {{
  const r = canvas.getBoundingClientRect();
  canvas.width = r.width * devicePixelRatio;
  canvas.height = r.height * devicePixelRatio;
  ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
}}
window.addEventListener("resize", resize);
resize();

function activeTypes() {{
  return new Set(typeBoxes.filter(b => b.checked).map(b => b.dataset.type));
}}

function nodeRadius(n) {{
  const scale = Number(nodescale.value) / 100;
  const frac = Math.sqrt(n.count / maxCount);
  const base = scale * (5 + 26 * frac);
  return n.hit ? base * 1.45 : base;
}}

function nodeMatches(n, q) {{
  if (!q) return false;
  if ((n.label || "").toLowerCase().includes(q) || (n.id || "").includes(q)) return true;
  return (n.aliases || []).some(a => String(a).toLowerCase().includes(q));
}}

function fitHits() {{
  const hits = nodes.filter(n => n.hit);
  if (!hits.length) return;
  let minx = Infinity, miny = Infinity, maxx = -Infinity, maxy = -Infinity;
  for (const n of hits) {{
    const r = nodeRadius(n) + 24;
    minx = Math.min(minx, n.x - r); maxx = Math.max(maxx, n.x + r);
    miny = Math.min(miny, n.y - r); maxy = Math.max(maxy, n.y + r);
  }}
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const bw = Math.max(80, maxx - minx), bh = Math.max(80, maxy - miny);
  const k = Math.max(0.35, Math.min(2.4, 0.78 * Math.min(w / bw, h / bh)));
  transform.k = k;
  transform.x = w / 2 - k * (minx + maxx) / 2;
  transform.y = h / 2 - k * (miny + maxy) / 2;
}}

function rebuild() {{
  const types = activeTypes();
  const wmin = Number(minw.value);
  wlabel.textContent = wmin;
  const q = search.value.trim().toLowerCase();
  const allowed = new Set(
    payload.nodes.filter(n => types.has(n.type)).map(n => n.id)
  );
  edges = payload.edges.filter(e =>
    e.weight >= wmin && allowed.has(e.source) && allowed.has(e.target)
  );
  const used = new Set();
  edges.forEach(e => {{ used.add(e.source); used.add(e.target); }});
  const prev = Object.fromEntries(nodes.map(n => [n.id, n]));
  nodes = payload.nodes.filter(n => used.has(n.id)).map(n => {{
    const old = prev[n.id];
    return Object.assign({{
      x: old ? old.x : (Math.random()-0.5)*800,
      y: old ? old.y : (Math.random()-0.5)*600,
      vx: old ? old.vx : 0,
      vy: old ? old.vy : 0
    }}, n);
  }});
  if (q) {{
    nodes.forEach(n => {{ n.hit = nodeMatches(n, q); }});
    const nHit = nodes.filter(n => n.hit).length;
    document.getElementById("search-status").textContent =
      nHit ? nHit + " matching node" + (nHit === 1 ? "" : "s") + " highlighted" : "No matching nodes in the current graph";
    fitHits();
  }} else {{
    nodes.forEach(n => {{ n.hit = false; }});
    document.getElementById("search-status").textContent = "";
  }}
  document.getElementById("n-nodes").textContent = nodes.length;
  document.getElementById("n-edges").textContent = edges.length;
  document.getElementById("n-papers").textContent = payload.stats.n_papers_with_entities;
  document.getElementById("n-all").textContent = payload.stats.n_edges;
  const maxW = edges.reduce((m,e) => Math.max(m, e.weight), 1);
  minw.max = String(Math.max(2, Math.min(20, maxW)));
  running = true;
}}

function tick() {{
  if (!running) return;
  const n = nodes.length;
  if (!n) return;
  for (let i = 0; i < n; i++) {{
    const a = nodes[i];
    for (let j = i+1; j < n; j++) {{
      const b = nodes[j];
      let dx = a.x - b.x, dy = a.y - b.y;
      let d2 = dx*dx + dy*dy + 0.01;
      const sep = nodeRadius(a) + nodeRadius(b) + 10;
      let f = (sep * sep) / d2;
      dx *= f * 0.08; dy *= f * 0.08;
      a.vx += dx; a.vy += dy;
      b.vx -= dx; b.vy -= dy;
    }}
    a.vx += (-a.x) * 0.002;
    a.vy += (-a.y) * 0.002;
  }}
  const idx = Object.fromEntries(nodes.map(n => [n.id, n]));
  const maxW = edges.reduce((m,e) => Math.max(m, e.weight), 1);
  for (const e of edges) {{
    const a = idx[e.source], b = idx[e.target];
    if (!a || !b) continue;
    let dx = b.x - a.x, dy = b.y - a.y;
    const dist = Math.sqrt(dx*dx + dy*dy) + 0.01;
    const rest = 90 - 40 * (e.weight / maxW);
    const k = 0.01 + 0.04 * (e.weight / maxW);
    const f = (dist - rest) * k;
    dx = dx / dist * f; dy = dy / dist * f;
    a.vx += dx; a.vy += dy;
    b.vx -= dx; b.vy -= dy;
  }}
  for (const a of nodes) {{
    if (a.fixed) continue;
    a.vx *= 0.85; a.vy *= 0.85;
    a.x += a.vx; a.y += a.vy;
  }}
}}

function world(ev) {{
  const r = canvas.getBoundingClientRect();
  return {{
    x: (ev.clientX - r.left - transform.x) / transform.k,
    y: (ev.clientY - r.top - transform.y) / transform.k
  }};
}}

function findNode(p) {{
  let best = null, bestD = 14 / transform.k;
  for (const n of nodes) {{
    const d = Math.hypot(n.x - p.x, n.y - p.y);
    const rad = nodeRadius(n);
    if (d < Math.max(bestD, rad)) {{ best = n; bestD = d; }}
  }}
  return best;
}}

function neighbors(id) {{
  const out = [];
  for (const e of edges) {{
    if (e.source === id) out.push({{ other: e.target, e }});
    else if (e.target === id) out.push({{ other: e.source, e }});
  }}
  return out.sort((a,b) => b.e.weight - a.e.weight);
}}

function drawNode(n, {{dim, searching}}) {{
  const r = nodeRadius(n);
  const fs = Number(fontsize.value);
  if (n.hit) {{
    ctx.beginPath();
    ctx.strokeStyle = "rgba(244, 196, 48, 0.45)";
    ctx.lineWidth = 14;
    ctx.arc(n.x, n.y, r + 8, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.strokeStyle = "#f4c430";
    ctx.lineWidth = 4;
    ctx.arc(n.x, n.y, r + 3, 0, Math.PI * 2);
    ctx.stroke();
  }}
  ctx.beginPath();
  ctx.fillStyle = dim ? "#d9d3c7" : colors[n.type] || "#444";
  ctx.strokeStyle = n.hit ? "#1d1a16" : "#fff";
  ctx.lineWidth = n.hit ? 3 : 1;
  ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
  ctx.fill(); ctx.stroke();
  const showLabel = n.hit || (!dim && !searching && (transform.k > 0.7 || n.count > 4 || n === pinned || n === hover));
  if (showLabel) {{
    ctx.fillStyle = n.hit ? "#7a4e00" : "#1d1a16";
    ctx.font = (n.hit ? "700 " : "400 ") + (n.hit ? fs + 2 : fs) + "px IBM Plex Sans, sans-serif";
    ctx.fillText(n.label.slice(0, 48), n.x + r + 4, n.y + fs * 0.35);
  }}
}}

function draw() {{
  const w = canvas.clientWidth, h = canvas.clientHeight;
  ctx.save();
  ctx.clearRect(0, 0, w, h);
  ctx.translate(transform.x, transform.y);
  ctx.scale(transform.k, transform.k);
  const idx = Object.fromEntries(nodes.map(n => [n.id, n]));
  const maxW = edges.reduce((m,e) => Math.max(m, e.weight), 1);
  const searching = nodes.some(n => n.hit);
  const focus = pinned || hover;
  const neigh = (!searching && focus) ? new Set([focus.id, ...neighbors(focus.id).map(x => x.other)]) : null;
  for (const e of edges) {{
    const a = idx[e.source], b = idx[e.target];
    if (!a || !b) continue;
    const bothHit = a.hit && b.hit;
    const dim = searching ? !bothHit : (neigh && !(neigh.has(a.id) && neigh.has(b.id)));
    ctx.strokeStyle = dim ? "rgba(80,70,60,0.05)" : (bothHit ? "rgba(196,140,20,0.7)" : "rgba(80,70,60,0.35)");
    ctx.lineWidth = (bothHit ? 1.6 : 0.6) + 4 * (e.weight / maxW);
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
  }}
  const rest = nodes.filter(n => !n.hit);
  const hits = nodes.filter(n => n.hit);
  for (const n of rest) {{
    const dim = searching || (neigh && !neigh.has(n.id));
    drawNode(n, {{dim, searching}});
  }}
  for (const n of hits) drawNode(n, {{dim: false, searching}});
  ctx.restore();
}}

function loop() {{
  if (running) {{
    for (let i = 0; i < 2; i++) tick();
  }}
  draw();
  requestAnimationFrame(loop);
}}

typeBoxes.forEach(b => b.addEventListener("change", rebuild));
minw.addEventListener("input", rebuild);
search.addEventListener("input", rebuild);
fontsize.addEventListener("input", () => {{ flabel.textContent = fontsize.value; }});
nodescale.addEventListener("input", () => {{ nslabel.textContent = nodescale.value; }});

canvas.addEventListener("mousemove", ev => {{
  const p = world(ev);
  if (drag && drag.node) {{
    drag.node.x = p.x; drag.node.y = p.y;
    drag.node.vx = 0; drag.node.vy = 0;
    return;
  }}
  if (drag && drag.pan) {{
    transform.x += ev.movementX;
    transform.y += ev.movementY;
    return;
  }}
  hover = findNode(p);
  canvas.style.cursor = hover ? "pointer" : "grab";
  if (hover) {{
    const rels = neighbors(hover.id).slice(0, 8).map(x => {{
      const other = nodes.find(n => n.id === x.other);
      return `${{x.e.relation}} ×${{x.e.weight}} → ${{other ? other.label : x.other}}`;
    }}).join("<br>");
    tooltip.style.display = "block";
    tooltip.style.left = (ev.clientX - canvas.getBoundingClientRect().left + 12) + "px";
    tooltip.style.top = (ev.clientY - canvas.getBoundingClientRect().top + 12) + "px";
    tooltip.innerHTML = `<b>${{hover.label}}</b><br>${{hover.type}} in ${{hover.count}} abstracts` + (rels ? "<br><br>" + rels : "");
  }} else tooltip.style.display = "none";
}});
canvas.addEventListener("mousedown", ev => {{
  const p = world(ev);
  const n = findNode(p);
  if (n) {{
    drag = {{ node: n }};
    n.fixed = true;
  }} else drag = {{ pan: true }};
}});
window.addEventListener("mouseup", () => {{ drag = null; }});
canvas.addEventListener("click", ev => {{
  const n = findNode(world(ev));
  pinned = n;
  if (!n) {{ selectedBox.style.display = "none"; return; }}
  const rows = neighbors(n.id).slice(0, 30).map(x => {{
    const other = payload.nodes.find(m => m.id === x.other);
    return `<li><code>${{x.e.relation}}</code> (${{x.e.weight}}) ${{other ? other.label : x.other}}</li>`;
  }}).join("");
  selectedBox.style.display = "block";
  selectedBox.innerHTML = `<h2>${{n.label}}</h2>
    <div>${{n.type}} · ${{n.count}} abstracts</div>
    <div style="margin-top:8px;color:#6b645b">Strongest links</div>
    <ul>${{rows || "<li>none at this filter</li>"}}</ul>`;
}});
canvas.addEventListener("wheel", ev => {{
  ev.preventDefault();
  const r = canvas.getBoundingClientRect();
  const mx = ev.clientX - r.left, my = ev.clientY - r.top;
  const factor = ev.deltaY < 0 ? 1.08 : 0.92;
  transform.x = mx - (mx - transform.x) * factor;
  transform.y = my - (my - transform.y) * factor;
  transform.k *= factor;
}}, {{ passive: false }});

(function init() {{
  const w = canvas.clientWidth, h = canvas.clientHeight;
  transform = {{ x: w/2, y: h/2, k: 0.9 }};
  const weights = payload.edges.map(e => e.weight);
  minw.value = "1";
  rebuild();
  for (let i = 0; i < 180; i++) tick();
  running = true;
  loop();
}})();
</script>
</body>
</html>
"""


def _load_records(ner_csv: Path) -> List[dict]:
    df = pd.read_csv(ner_csv)
    if "entities" not in df.columns:
        raise ValueError(f"{ner_csv} has no entities column")
    cols = [c for c in ("pii", "doi", "entities") if c in df.columns]
    return df[cols].to_dict(orient="records")


@tool(
    name="plot_ner_graph",
    description=(
        "Build a browser knowledge graph from abstract NER. Nodes are entities; "
        "an edge is the tag pair of two entities that co-occur in the same abstract "
        "(MAT + PRO → MAT_PRO). Edge weight is how often that pair and link appear "
        "in the corpus. Writes HTML, node CSV, and edge CSV."
    ),
    parameters={
        "type": "object",
        "properties": {
            "slug": {"type": "string", "description": "Run slug; default NER CSV is {slug}_abstract_ner.csv"},
            "ner_csv": {"type": "string", "description": "Override path to the NER CSV"},
            "output_html": {"type": "string", "description": "Output HTML path"},
            "max_nodes": {"type": "integer", "description": "Keep the most frequent N entities (default 200)"},
            "min_weight": {"type": "integer", "description": "Drop edges rarer than this (default 2)"},
            "max_edges": {"type": "integer", "description": "Keep the strongest N edges after filtering (default 1500)"},
        },
        "required": ["slug"],
    },
)
def plot_ner_graph(
    slug: str,
    ner_csv: Optional[str] = None,
    output_html: Optional[str] = None,
    max_nodes: int = 200,
    min_weight: int = 2,
    max_edges: int = 1500,
) -> dict:
    cfg = get_config()
    qdir = cfg.query_dir(slug)
    src = Path(ner_csv) if ner_csv else qdir / f"{slug}_abstract_ner.csv"
    if not src.is_file():
        return {"success": False, "error": f"NER CSV not found: {src}"}
    out_html = Path(output_html) if output_html else qdir / f"{slug}_ner_graph.html"
    out_dir = out_html.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    begin_step("plot_ner_graph", str(src))
    records = _load_records(src)
    nodes, edges, stats = build_entity_graph(records)
    shown_nodes, shown_edges = _trim_graph(
        nodes,
        edges,
        max_nodes=max_nodes or 0,
        min_weight=min_weight or 1,
        max_edges=max_edges or 0,
    )

    nodes_csv = out_html.with_name(f"{slug}_ner_graph_nodes.csv")
    edges_csv = out_html.with_name(f"{slug}_ner_graph_edges.csv")
    pd.DataFrame(shown_nodes).to_csv(nodes_csv, index=False)
    pd.DataFrame(shown_edges).to_csv(edges_csv, index=False)

    payload = {
        "title": f"{slug} entity graph",
        "colors": TYPE_COLORS,
        "labels": TYPE_LABELS,
        "stats": stats,
        "nodes": shown_nodes,
        "edges": shown_edges,
    }
    out_html.write_text(_html_page(f"{slug} entity graph", payload), encoding="utf-8")
    end_step("plot_ner_graph", f"{len(shown_nodes)} nodes, {len(shown_edges)} edges -> {out_html}")
    return {
        "success": True,
        "html_path": str(out_html),
        "nodes_csv": str(nodes_csv),
        "edges_csv": str(edges_csv),
        "n_nodes": len(shown_nodes),
        "n_edges": len(shown_edges),
        "n_nodes_full": stats["n_nodes"],
        "n_edges_full": stats["n_edges"],
        "n_papers_with_entities": stats["n_papers_with_entities"],
        "error": None,
    }
