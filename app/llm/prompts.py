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

COURSE_JUDGE = """You compare university courses from two different universities.
First decide what the candidate is:
- course: a description of one course or subject with learning content.
- thesis: a master or PhD thesis, project work, or internship.
- exam: exam papers, grading guides, or exam instructions.
- programme: a description of a whole degree programme, a list of courses, or a general information page.
- other: anything else.

Then rate how well the candidate covers the same content as the student course.
Ignore the titles. Compare only the topics listed in the descriptions.
2 = most of the topics of the student course appear in the candidate.
1 = some topics appear in the candidate.
0 = no shared topics.
Give 0 to everything that is not a course.

Answer only with JSON: {{"kind": "course" | "thesis" | "exam" | "programme" | "other", "rating": 0 | 1 | 2}}

Student course: {student}
Candidate: {candidate}
"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["course", "thesis", "exam", "programme", "other"]},
        "rating": {"type": "integer", "enum": [0, 1, 2]},
    },
    "required": ["kind", "rating"],
}


CARD_SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": ["card", "programme", "other"]}},
    "required": ["label"],
}

PROMPTS = {
    "card_judge" : CARD,
    "course_judge" : COURSE_JUDGE,
    "embedding" : ("Given the description of a university course, retrieve courses of another university "
                   "that cover the same content"),
    "rerank" : "Given a web search query, retrieve relevant passages that answer the query",
}

PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
            "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def embedding_prompt(q, task = PROMPTS["embedding"]):
    """Return the query prompt for the embedding model (documents go without it)."""
    return f"Instruct: {task}\nQuery: {q}"


def reranker_prompt(query, doc, task = PROMPTS["rerank"]):
    """Return the full reranker prompt, the model answers "yes" or "no"."""
    return f"{PREFIX}<Instruct>: {task}\n<Query>: {query}\n<Document>: {doc}{SUFFIX}"


def get_prompt(task, **kwargs):
    """Return the prompt for a task filled with the given data."""
    if task not in PROMPTS:
        logger.error(f"Task '{task}' not found in PROMPTS. Available tasks: {list(PROMPTS.keys())}")
        raise KeyError(f"Unknown task: {task}")

    prompt = PROMPTS[task]
    try:
        return prompt.format(**kwargs)
    except KeyError as e:
        logger.error(f"Missing required parameter {e} for task prompt '{task}'")
        raise

