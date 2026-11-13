"""Local LLM that decides UNCERTAIN cases of PageChecker / PDFChecker. """

import json
import logging
import os
import re
import time

import httpx

logger = logging.getLogger(__name__)

LLM_URL = os.environ.get("CARD_LLM_URL", "http://127.0.0.1:8080/v1").rstrip("/")
TIMEOUT = float(os.environ.get("CARD_LLM_TIMEOUT", "30"))
MAX_CHARS = 4000
RETRY_AFTER = 60    
HEADING = re.compile(r"(?m)^#{1,4}\s+(.+?)\s*#*\s*$")    
OUTLINE_CHARS = 800
LIST_BLOCK_MIN = 400      
LIST_BLOCK_PUNCT = 250 
SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": ["card", "programme", "other"]}}, "required": ["label"]}       

PROMPT = """You classify pages scraped from university websites. Read the page and choose exactly one label:

"card"      - a description of ONE single course/subject (course syllabus, module description, Modulbeschreibung,
              karta przedmiotu). Typical content: course title, ECTS, learning outcomes, course contents,
              assessment/examination, prerequisites, lecturer, hours.
"programme" - a page about one bachelor or master degree programme, a curriculum / study plan, or a list or
              catalogue of courses that links to course descriptions (also an Erasmus/exchange course catalogue).
              A table or list of MANY course titles is "programme", even when every row has ECTS, semester,
              language or teacher: a card describes one course in detail (contents, outcomes, assessment).
"other"     - anything else: home pages, news, contacts, staff, login, admission in general, fees, housing,
              library, regulations, PhD/doctoral or postgraduate studies, summer schools, language courses,
              executive courses, error pages, cookie or privacy pages.

Answer only with JSON: {{"label": "card" | "programme" | "other"}}

URL: {url}
Title: {title}
Page content:
---
{text}
---"""

down_since: float | None = None

def is_list_block(par):
    """Long paragraph with almost no sentence punctuation and no table."""
    if len(par) < LIST_BLOCK_MIN or par.lstrip().startswith("|"):
        return False
    return len(re.findall(r"[.!?;]", par)) < len(par) / LIST_BLOCK_PUNCT


def clean_text(text, max_chars=MAX_CHARS):
    """Removes markdown images/links and extra whitespace, truncates to max_chars."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text or "")
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    headings = [h.strip() for h in HEADING.findall(text)]
    if len(headings) >= 2:
        pars = [p for p in text.split("\n\n") if not is_list_block(p)]
        outline = "Headings: " + " | ".join(headings)[:OUTLINE_CHARS]
        text = outline + "\n\n" + "\n\n".join(pars)
    return text[:max_chars]


def llm_label(text, url=None, title=None):
    """Returns "card" / "programme" / "other", or None when the LLM is disabled or unreachable."""
    global down_since
    if os.environ.get("CARD_LLM", "").lower() == "off":
        return None
    if down_since is not None and time.monotonic() - down_since < RETRY_AFTER:
        return None
    prompt = PROMPT.format(url=url or "-", title=(title or "-")[:200], text=clean_text(text))
    try:
        r = httpx.post(f"{LLM_URL}/chat/completions", timeout=TIMEOUT, json={
            "model": "card-judge", "temperature": 0, "max_tokens": 20,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object", "schema": SCHEMA}})
        r.raise_for_status()
        raw = r.json()["choices"][0]["message"]["content"] or ""
    except (httpx.HTTPError, KeyError, ValueError) as e:
        if down_since is None:
            logger.warning(f"LLM fallback unavailable ({LLM_URL}): {e}")
        down_since = time.monotonic()
        return None
    down_since = None
    try:
        label = str(json.loads(raw).get("label", "")).lower()
    except (ValueError, AttributeError):
        m = re.search(r"\b(card|programme|other)\b", raw.lower())
        label = m.group(1) if m else ""
    return label if label in ("card", "programme", "other") else None


def llm_is_card(text, url=None, title=None):
    """True / False, or None when the LLM gave no answer."""
    label = llm_label(text, url, title)
    return None if label is None else label == "card"
