from functools import cache
import numpy as np
from app.llm.qwen3 import Qwen3Embedding, Qwen3Reranker, Truncator
import re

POOL = 30
thesis_course = re.compile(r"\bthesis\b|master'?s?\b|masteroppgave|\bphd\b", re.I)
thesis_query = re.compile(r"thesis|master|dyplom|magister|doktor|\bphd\b", re.I)

@cache
def truncator():
    """Return one shared Truncator, loading the tokenizer takes a while."""
    return Truncator()

def check_if_thesis(courses, query, k):
    """Checks if courses to be matched are thesis"""
    checked = []

    if thesis_query.search(query):
        return courses
    for c in courses:
        if not thesis_course.search(c.title):
            checked.append(c)
    if len(checked) < k:
        return courses
    return checked


def check_by_term(courses, term, k):
    """Checks courses by term."""
    checked = []
    for c in courses:
        if c.term == term or c.term == "unknown":
            checked.append(c)
    if len(checked) < k:
        return courses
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


def select_by_titles(queries, courses, k = 20):
    """Pick cards to download by comparing the course description with catalogue titles."""
    titles = [c.title for c in courses]
    return [[courses[i] for i in idx] for idx in rank(queries, titles, k)]


def match(query, courses, k = 3, term = None):
    """Return the best matches by comparing with the title and description of each card."""
    courses = check_if_thesis(courses, query, k)
    if term is not None:
        checked = check_by_term(courses, term, k)
        courses = checked
    docs = [card_text(c) for c in courses]
    idx = rank([query], docs, k)[0]
    return [courses[i] for i in idx]
