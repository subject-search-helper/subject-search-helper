import logging
import re
from functools import cache

import numpy as np

from app import config
from app.llm import client
from app.llm.prompts import JUDGE_SCHEMA, get_prompt
from app.llm.qwen3 import Qwen3Embedding, Qwen3Reranker, Truncator

logger = logging.getLogger(__name__)

POOL = 30
thesis_course = re.compile(r"\bthesis\b|master'?s?\b|masteroppgave|\bphd\b", re.IGNORECASE)
thesis_query = re.compile(r"\bthesis\b|master|dyplom|magister|doktor|\bphd\b", re.IGNORECASE)

@cache
def truncator():
    """Return one shared Truncator, loading the tokenizer takes a while."""
    return Truncator()

def check_if_thesis(courses, query, k):
    """Checks if courses to be matched are thesis"""
    checked = []

    if thesis_query.search(query):
        logger.debug("FILTER thesis: query is a thesis, not applied")
        return courses
    for c in courses:
        if not thesis_course.search(c.title):
            checked.append(c)
    if len(checked) < k:
        logger.debug("FILTER thesis %d -> %d < k = %d, not applied", len(courses), len(checked), k)
        return courses
    logger.debug("FILTER thesis %d -> %d", len(courses), len(checked))
    return checked


def check_by_term(courses, term, k):
    """Checks courses by term."""
    checked = []
    for c in courses:
        if c.term == term or c.term == "unknown":
            checked.append(c)
    if len(checked) < k:
        logger.debug("FILTER term=%s %d -> %d < k = %d, not applied", term, len(courses), len(checked), k)
        return courses
    logger.debug("FILTER term=%s %d -> %d", term, len(courses), len(checked))
    return checked

def card_text(course):
    """Return the card text for the models: title and description."""
    return f"{course.title}. {course.description}"


def rank(queries, docs, k, pool = POOL):
    """Return indices of the k best docs for each query."""
    trunc = truncator()
    queries, docs = trunc(queries), trunc(docs)

    emb = Qwen3Embedding()
    sims = emb.encode_queries(queries) @ emb.encode_docs(docs).T

    rr = Qwen3Reranker()
    result = []
    for query, row in zip(queries, sims):
        candidates = list(np.argsort(-row)[:pool])
        result.append(rr.rerank(query, docs, candidates)[:k])
    return result

def judge(query, candidates, k = 3):
    """LLM judges if the candidates are similar or not"""
    accepted = []
    for c in candidates:
        prompt = get_prompt("course_judge", student = query[:700], candidate = card_text(c)[:700])   
        answer = client.chat_json(prompt, config.JUDGE_MODEL, max_tokens = 40, schema = JUDGE_SCHEMA)
        if answer is None:
            logger.warning("Model didn't give an answer")
            continue
        if answer["kind"] == "course" and answer["rating"] >= 1:
            accepted.append(c)
        if len(accepted) == k:
            break
    return accepted

def select_by_titles(queries, courses, k = 20):
    """Pick cards to download by comparing the course description with catalogue titles."""
    titles = [c.title for c in courses]
    return [[courses[i] for i in idx] for idx in rank(queries, titles, k)]


def match(query, courses, k = 5, term = None):
    """Return the best matches by comparing with the title and description of each card."""
    total = len(courses)
    courses = check_if_thesis(courses, query, k)
    if term is not None:
        checked = check_by_term(courses, term, k)
        courses = checked
    logger.info("MATCH catalogue %d cards, after filters %d, k = %d", total, len(courses), k)
    docs = [card_text(c) for c in courses]
    idx = rank([query], docs, k)[0]
    return [courses[i] for i in idx]
