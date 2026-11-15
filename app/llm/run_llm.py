import argparse
import json
import logging
from app import logging_config
import app.config as config
from app.llm import client
from app.llm.prompts import CARD_SCHEMA, get_prompt
from app.llm.server import LlmServer
from pathlib import Path
from app.matching import catalog, matcher

logger = logging.getLogger("app.llm.run_llm")

CATALOG = config.ROOT / "app" / "data" / "catalogs" / "uio.no.jsonl"
QUERIES = config.ROOT / "tests" / "matching_eval" / "data" / "queries_pg.jsonl"

CARD_EXAMPLES = [
    ("card", "# Machine Learning\n\nCode: ML-101\nECTS: 5\nSemester: winter\n"
             "Language of instruction: English\n\n## Course description\n"
             "Introduction to supervised and unsupervised learning, "
             "evaluation metrics, overfitting and regularization."),
    ("other", "404 Not Found. The page you requested could not be found."),
]

def check_card_judge(server):
    """Ask the card judge about example pages and compare with the expected label."""
    server.load(config.CARD_JUDGE_MODEL)
    for expected, text in CARD_EXAMPLES:
        prompt = get_prompt("card_judge", url = "-", title = "-", text = text)
        answer = client.chat_json(prompt, config.CARD_JUDGE_MODEL, max_tokens = 20, schema = CARD_SCHEMA)
        if (answer or {}).get("label") != expected:
            logger.warning("Wrong answer: expected %s, got %s", expected, answer)
        else:
            logger.info("Answer OK: expected: %s, got: %s", expected, answer)


def check_match(server, titles = None):
    """Match the student cards with the catalogue, let the judge check the candidates and log the best courses."""
    server.load(config.EMB_MODEL)
    server.load(config.RER_MODEL)
    courses = catalog.load(CATALOG)
    students = [json.loads(line) for line in QUERIES.open(encoding = "utf-8")]
    if titles:
        students = [s for s in students if s["title"] in titles]
    logger.info("Courses number: %s, student courses: %s", len(courses), len(students))
    results = []
    for student in students:
        query = f"{student['title']}. {student['description']}"
        results.append((student, query, matcher.match(query, courses, term = student["term"])))
    server.load(config.JUDGE_MODEL)
    for student, query, best in results:
        accepted = matcher.judge(query, best)
        logger.info("Student card: %s (%s)", student["title"], student["term"])
        for i, b in enumerate(accepted, 1):
            logger.info("%d. %s | %s", i, b.title, b.url)
        if not accepted:
            logger.info("No match")
        elif len({c.title for c in accepted}) < len(accepted):
            logger.warning("Duplicates in top %d", len(accepted))



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", choices = ["card", "all", "match"], default = "all")
    parser.add_argument("--models-max", type = int, default = 1)
    parser.add_argument("--titles", nargs = "+", default = None)
    args = parser.parse_args()

    checks = {"card": check_card_judge, "match": lambda server: check_match(server, args.titles)}
    names = list(checks) if args.check == "all" else [args.check]

    with LlmServer(models_max = args.models_max) as server:
        for name in names:
            try:
                checks[name](server)
            except (RuntimeError, TimeoutError) as e:
                logger.error("Check %s failed: %s", name, e)


if __name__ == "__main__":
    main()
