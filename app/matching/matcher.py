from functools import cache
import numpy as np
from app.llm.qwen3 import Qwen3Embedding, Qwen3Reranker, Truncator
import re
import logging
import re
from functools import cache

import numpy as np

from app import config
from app.llm import client
from app.llm.prompts import JUDGE_SCHEMA, get_prompt
from app.llm.qwen3 import Qwen3Embedding, Qwen3Reranker, Truncator

logger = logging.getLogger(__name__)

RERANK_POOL = 30
thesis_course = re.compile(r"\bthesis\b|\bmaster'?s?\b|masteroppgave|\bphd\b|dyplom|magisterska|inżynierska|abschlussarbeit|masterarbeit|bachelorarbeit|mémoire|projet de fin|\btesis\b|trabajo fin|\btez\b|bitirme|diplomsko|diplomski", re.IGNORECASE)
thesis_query = re.compile(r"\bthesis\b|\bmaster'?s?\b|dyplom|magister|doktor|\bphd\b", re.IGNORECASE)

@cache
def truncator():
    '''Creates Truncator, since loading the tokenizer takes a while

    Returns:
        Truncator: shared text truncator
    '''    
    return Truncator()

def check_if_thesis(courses, query, k):
    '''Checks if in student subject or in catalog there is a subject about thesis and takes them out of filtering unless the query is about thesis

    Args:
        courses (list): list of courses from the catalog
        query (str): student's subject
        k (int): number of recommendation

    Returns:
        list: list of all courses, which are not thesis
    '''    
    checked = []

    if thesis_query.search(query):
        logger.debug("FILTER thesis: query is a thesis, not applied")
        return courses
    for c in courses:
        if not thesis_course.search(c.title):
            checked.append(c)
    if len(checked) < k:
        logger.debug("Thesis filter not applied, because %d -> %d < k = %d", len(courses), len(checked), k)
        return courses
    logger.debug("Cards filtered, which were thesis: %d -> %d", len(courses), len(checked))
    return checked


def check_by_term(courses, term, k):
    '''Checks courses by term

    Args:
        courses (list): list of courses in a catalog
        term (str): student's subject term
        k (int): number of recommendation

    Returns:
        list: courses in the student's term, in both terms or with unknown term
    '''    
    checked = []
    for c in courses:
        if c.term in (term, "both", "unknown"):
            checked.append(c)
    if len(checked) < k:
        logger.debug("Term filter not applied=%s %d -> %d < k = %d", term, len(courses), len(checked), k)
        return courses
    logger.debug("Term filter=%s %d -> %d", term, len(courses), len(checked))
    return checked

def card_text(course):
    '''Combines title and description together

    Args:
        course (Course): course from the catalog

    Returns:
        str: text for models
    '''    
    if course.description:
        return f"{course.title}. {course.description}"
    return course.title

def rank(queries, docs, k, pool = RERANK_POOL):
    '''Pick the pool most similar courses by embeddings, then rerank them.

    Args:
        queries (list): student's subjects
        docs (list): course texts from card_text
        k (int): number of recommendations
        pool (int, optional): number of subjects going to reranker. Defaults to RERANK_POOL.

    Returns:
        list: for each query, indexes of the k best courses after reranking
    '''    
    trunc = truncator()
    queries, docs = trunc(queries), trunc(docs)

    embedder = Qwen3Embedding()
    sims = embedder.encode_queries(queries) @ embedder.encode_docs(docs).T

    reranker = Qwen3Reranker()
    result = []
    for query, row in zip(queries, sims):
        candidates = list(np.argsort(-row)[:pool])
        result.append(reranker.rerank(query, docs, candidates)[:k])
    return result

def match(query, courses, k = 5, term = None):
    '''Main function, which filters first by thesis, term and then chooses the best matches

    Args:
        query (str): student's subject
        courses (list): list of courses in catalog
        k (int, optional): number of recommendations. Defaults to 5.
        term (str, optional): student's term. Defaults to None.

    Returns:
        list: list of the best matches
    '''    
    total = len(courses)
    courses = check_if_thesis(courses, query, k)
    if term is not None:
        checked = check_by_term(courses, term, k)
        courses = checked
    logger.info("MATCH catalogue %d cards, after filters %d, k = %d", total, len(courses), k)
    docs = [card_text(c) for c in courses]
    idx = rank([query], docs, k)[0]
    return [courses[i] for i in idx]
