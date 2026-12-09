import argparse
import json
import logging
from app import logging_config
import app.config as config
from app.llm import client
from app.llm.prompts import CARD_SCHEMA, get_prompt
from app.llm.server import LlmServer
from app.paths import CATALOG, EXAMPLE_INPUT
from app.matching import catalog, matcher

logger = logging.getLogger("app.benchmarks.run_llm")

CARD_EXAMPLES = [
    ("card", "Title: CS205 Databases | University\nHeadings:\n# CS205 Databases\n## Course information\n"
             "## Learning outcomes\n## Course content\n## Teaching methods\n## Assessment\n## Literature\n"
             "Text: ECTS credits: 6. Semester: winter. Language of instruction: English. Type: lecture and exercises, "
             "2+2 hours per week. Lecturer: Prof. Smith. Prerequisites: Introduction to Programming. "
             "After the course students are able to design relational databases. Examination: written exam."),
    ("card", "Title: Karta przedmiotu Bazy danych | Uczelnia\nHeadings:\n# Bazy danych\n## Informacje ogólne\n"
             "## Efekty uczenia się\n## Treści programowe\n## Metody dydaktyczne\n## Forma i warunki zaliczenia\n"
             "## Literatura\nText: Kod przedmiotu INF205, punkty ECTS 6, semestr 3, język wykładowy polski, "
             "wykład 30h, laboratorium 30h. Prowadzący. Wymagania wstępne."),
    ("programme", "Title: Curriculum Bachelor programme Computer Science | University\nHeadings:\n# Curriculum\n"
                  "## 1st semester\n## 2nd semester\n## Elective courses\n"
                  "Text: | Code | Course title | ECTS | Type | Hours |\n"
                  "| CS101 | Introduction to Programming | 6 | Compulsory | 4 |\n"
                  "| MA101 | Linear Algebra | 5 | Compulsory | 4 |\n"
                  "| PH102 | Physics I | 5 | Compulsory | 3 |\n"
                  "| CS205 | Databases | 6 | Elective | 4 |"),
    ("programme", "Title: Kurskatalog für Austauschstudierende | Referat Internationales\nHeadings:\n"
                  "# Kurse für Erasmus-Austauschstudierende\n## Kurskatalog\n## Englischsprachige Lehrveranstaltungen\n"
                  "Text: Liste der Lehrveranstaltungen für Austauschstudierende nach Fakultät und Semester: "
                  "Titel, ECTS, Sprache, Niveau. Links zu den Modulbeschreibungen für das Learning Agreement."),
    ("other", "Title: Doctoral studies | University\nHeadings:\n# PhD programmes\n## Doctoral school\n"
              "## Postgraduate and continuing education\nText: Doctoral candidates, supervisors, dissertation, "
              "research proposal, executive education, lifelong learning, certificate courses."),
    ("other", "Title: Language courses | Language Centre\nHeadings:\n# German language courses\n## Intensive course\n"
              "## Placement test\n## Course levels A1-C2\nText: Learn German before your studies. Course dates, fees, "
              "registration for the language course, certificate."),
]

def check_card_judge(server):
    '''Compares models answer with expected about example pages

    Args:
        server (LlmServer): running LLM server
    '''    
    server.load(config.CARD_JUDGE_MODEL)
    for expected, text in CARD_EXAMPLES:
        prompt = get_prompt("card_judge", url = "-", title = "-", text = text)
        answer = client.chat_json(prompt, config.CARD_JUDGE_MODEL, max_tokens = 20, schema = CARD_SCHEMA)
        if (answer or {}).get("label") != expected:
            logger.warning("Wrong answer: expected %s, got %s", expected, answer)
        else:
            logger.info("Answer OK: expected: %s, got: %s", expected, answer)


def check_match(server, titles = None):
    '''Match the student cards with the catalogue

    Args:
        server (LlmServer): running LLM server
        titles (list, optional): titles of student courses to check. Defaults to None.
    '''    
    server.load(config.EMB_MODEL)
    server.load(config.RER_MODEL)
    courses = catalog.load(CATALOG)
    students = json.load(EXAMPLE_INPUT.open(encoding = "utf-8"))["students"]
    if titles:
        students = [s for s in students if s["title"] in titles]
    logger.info("Courses number: %s, student courses: %s", len(courses), len(students))
    results = []
    for student in students:
        query = f"{student['title']}. {student['description']}"
        results.append((student, query, matcher.match(query, courses, term = student["term"])))
    for student, query, best in results:
        logger.info("Student card: %s (%s)", student["title"], student["term"])
        for i, b in enumerate(best, 1):
            logger.info("%d. %s | %s", i, b.title, b.url)
        if not best:
            logger.info("No match")
        elif len({c.title for c in best}) < len(best):
            logger.warning("Duplicates in top %d", len(best))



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
