import logging

logger = logging.getLogger(__name__)

CARD = """You classify pages scraped from university websites. Read the page and choose exactly one label:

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

CARD_SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": ["card", "programme", "other"]}},
    "required": ["label"],
}

PROMPTS = {
    "card_judge" : CARD,
    "embedding" : ("Given the description of a university course, retrieve courses of another university "
                   "that cover the same content"),
    "rerank" : "Given a web search query, retrieve relevant passages that answer the query",
}

PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
            "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def embedding_prompt(query, task = PROMPTS["embedding"]):
    '''Creates a query for the embedding model

    Args:
        query (str): query with the student subject
        task (str, optional): prompt of the task. Defaults to PROMPTS["embedding"].

    Returns:
        str: prompt
    '''    
    return f"Instruct: {task}\nQuery: {query}"


def reranker_prompt(query, doc, task = PROMPTS["rerank"]):
    '''Creates prompt for the reranker model

    Args:
        query (str): query with the student subject
        doc (str): course text to judge
        task (str, optional): prompt of the task. Defaults to PROMPTS["rerank"].

    Returns:
        str: reranker prompt
    '''    
    return f"{PREFIX}<Instruct>: {task}\n<Query>: {query}\n<Document>: {doc}{SUFFIX}"


def get_prompt(task, **kwargs):
    '''Creates prompt for a task filled with the given data

    Args:
        task (str): name of the task
        **kwargs: values for the placeholders

    Raises:
        KeyError: if the task name is not known or missing parameter

    Returns:
        str: prompt for the task
    '''    
    if task not in PROMPTS:
        logger.error(f"Task '{task}' not found in PROMPTS. Available tasks: {list(PROMPTS.keys())}")
        raise KeyError(f"Unknown task: {task}")

    prompt = PROMPTS[task]
    try:
        return prompt.format(**kwargs)
    except KeyError as e:
        logger.error(f"Missing required parameter {e} for task prompt '{task}'")
        raise

