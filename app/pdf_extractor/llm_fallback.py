"""Local LLM that decides UNCERTAIN cases of PageChecker / PDFChecker. """

import logging
import os
import re
import time
from .utils import HEADING_REGEX
import app.config as config
from app.llm import client
from app.llm.prompts import CARD_SCHEMA, get_prompt

logger = logging.getLogger(__name__)

MAX_CHARS = 4000
RETRY_AFTER = 60
HEADING = re.compile(r"(?m)^#{1,4}\s+(.+?)\s*#*\s*$")
OUTLINE_CHARS = 800
LIST_BLOCK_MIN = 400
LIST_BLOCK_PUNCT = 250

down_since = None


def is_list_block(par):
    '''Checks if the paragraph is long, has almost no punctuation and is not a table

    Args:
        par (str): paragraph

    Returns:
        bool: True if it looks like a list block
    '''
    if len(par) < LIST_BLOCK_MIN or par.lstrip().startswith("|"):
        return False
    return len(re.findall(r"[.!?;]", par)) < len(par) / LIST_BLOCK_PUNCT


def clean_text_for_llm(text, max_chars = MAX_CHARS):
    '''Clean text in markdown for llm

    Args:
        text (str): text in markdown
        max_chars (int, optional): maximum number of characters. Defaults to MAX_CHARS.

    Returns:
        str: cleaned text cut to max_chars
    '''    
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text or "")
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    headings = [heading.strip() for heading in HEADING_REGEX.findall(text)]
    if len(headings) >= 2:
        pars = [par for par in text.split("\n\n") if not is_list_block(par)]
        outline = "Headings: " + " | ".join(headings)[:OUTLINE_CHARS]
        text = outline + "\n\n" + "\n\n".join(pars)
    return text[:max_chars]


def llm_label(text, url = None, title = None):
    '''LLM decides what kind of document it is

    Args:
        text (str): text of the document
        url (str, optional): url of the document. Defaults to None.
        title (str, optional): title of the document. Defaults to None.

    Returns:
        str or None: card, programme or other, None if the LLM is disabled or unreachable
    '''    
    global down_since
    if os.environ.get("CARD_LLM", "").lower() == "off":
        return None
    if down_since is not None and time.monotonic() - down_since < RETRY_AFTER:
        return None
    prompt = get_prompt("card_judge", url = url or "-", title = (title or "-")[:200], text = clean_text_for_llm(text))
    try:
        answer = client.chat_json(prompt, config.CARD_JUDGE_MODEL, max_tokens = 20, schema = CARD_SCHEMA)
    except RuntimeError as error:
        if down_since is None:
            logger.warning(f"LLM fallback unavailable ({config.LLM_URL}): {error}")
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
    '''Asks the LLM if the document is a subject card

    Args:
        text (str): text of the document
        url (str, optional): url of the document. Defaults to None.
        title (str, optional): title of the document. Defaults to None.

    Returns:
        bool or None: True if it is a card, None if the LLM gave no answer
    '''
    label = llm_label(text, url, title)
    return None if label is None else label == "card"
