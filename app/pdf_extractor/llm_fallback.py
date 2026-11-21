"""Local LLM that decides UNCERTAIN cases of PageChecker / PDFChecker. """

import json
import logging
import os
import re
import time

import httpx
import app.config as config
from app.llm import client
from app.llm.prompts import CARD_SCHEMA, get_prompt

logger = logging.getLogger(__name__)

LLM_URL = config.LLM_URL
MAX_CHARS = 4000
RETRY_AFTER = 60
HEADING = re.compile(r"(?m)^#{1,4}\s+(.+?)\s*#*\s*$")
OUTLINE_CHARS = 800
LIST_BLOCK_MIN = 400
LIST_BLOCK_PUNCT = 250

down_since = None


def is_list_block(par):
    """Long paragraph with almost no sentence punctuation and no table."""
    if len(par) < LIST_BLOCK_MIN or par.lstrip().startswith("|"):
        return False
    return len(re.findall(r"[.!?;]", par)) < len(par) / LIST_BLOCK_PUNCT


def clean_text(text, max_chars = MAX_CHARS):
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


def llm_label(text, url = None, title = None):
    """Returns "card" / "programme" / "other", or None when the LLM is disabled or unreachable."""
    global down_since
    if os.environ.get("CARD_LLM", "").lower() == "off":
        return None
    if down_since is not None and time.monotonic() - down_since < RETRY_AFTER:
        return None
    prompt = get_prompt("card_judge", url = url or "-", title = (title or "-")[:200], text = clean_text(text))
    try:
        answer = client.chat_json(prompt, config.CARD_JUDGE_MODEL, max_tokens = 20, schema = CARD_SCHEMA)
    except RuntimeError as e:
        if down_since is None:
            logger.warning(f"LLM fallback unavailable ({LLM_URL}): {e}")
        down_since = time.monotonic()
        return None
    if down_since is not None:
        logger.info("LLM fallback available again")
    down_since = None
    if not isinstance(answer, dict):
        return None
    label = str(answer.get("label", "")).lower()
    logger.debug(f"LLM card_judge url={url} label={label}")
    return label if label in ("card", "programme", "other") else None


def llm_is_card(text, url = None, title = None):
    """True / False, or None when the LLM gave no answer."""
    label = llm_label(text, url, title)
    return None if label is None else label == "card"
