"""Keyword expansion: user list or OpenAI-compatible LLM."""

from __future__ import annotations

import json
import logging
from typing import List, Optional

import requests

from ..config import get_config
from ..registry import tool

logger = logging.getLogger(__name__)

PROMPT = """You convert a materials-science research request into Crossref search phrases.
Return JSON only: {{"keywords": ["phrase1", "phrase2", ...]}}
Use 3 to 8 short phrases a paper title/abstract might contain.
Do not invent chemical formulas unless they are in the request.
Request: {query}
"""


@tool(
    name="generate_keywords",
    description="Turn a natural-language materials query into Crossref search phrases. Pass keywords to skip the LLM.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Natural language research request"},
            "keywords": {
                "type": "array",
                "items": {"type": "string"},
                "description": "If provided, returned as-is and the LLM is not called",
            },
        },
        "required": ["query"],
    },
)
def generate_keywords(query: str, keywords: Optional[List[str]] = None) -> dict:
    if keywords:
        cleaned = [k.strip() for k in keywords if k and k.strip()]
        return {"success": True, "keywords": cleaned, "source": "user", "error": None}

    cfg = get_config()
    if not cfg.llm_base_url:
        return {
            "success": False,
            "keywords": [],
            "source": "llm",
            "error": "No keywords given and MATRA_LLM_BASE_URL is not set",
        }

    url = cfg.llm_base_url + "/v1/chat/completions"
    payload = {
        "model": cfg.llm_model,
        "messages": [
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": PROMPT.format(query=query)},
        ],
        "temperature": 0.2,
    }
    headers = {"Authorization": f"Bearer {cfg.llm_api_key}", "Content-Type": "application/json"}
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=120)
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        text = text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text[: text.rfind("```")]
        data = json.loads(text)
        kws = [str(k).strip() for k in data.get("keywords", []) if str(k).strip()]
        if not kws:
            raise ValueError("LLM returned no keywords")
        return {"success": True, "keywords": kws, "source": "llm", "error": None}
    except Exception as exc:
        logger.exception("Keyword generation failed")
        return {"success": False, "keywords": [], "source": "llm", "error": str(exc)}
