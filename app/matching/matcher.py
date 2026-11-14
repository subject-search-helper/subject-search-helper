from functools import cache
import numpy as np
from app.llm.qwen3 import Qwen3Embedding, Qwen3Reranker, Truncator

POOL = 30

@cache
def truncator():
    """Return one shared Truncator, loading the tokenizer takes a while."""
    return Truncator()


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


def match(queries, courses, k = 3):
    """Return the best matches by comparing with the title and description of each card."""
    docs = [card_text(c) for c in courses]
    return [[courses[i] for i in idx] for idx in rank(queries, docs, k)]
