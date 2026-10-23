import argparse
import json
import logging
from app import logging_config
from app.llm.router import which_llm

logger = logging.getLogger("app.llm.run_llm")
#logger = logging.getLogger(__name__)

EXAMPLES = {
    "recommend_university": [
        {
            "name": "ACiR, semestr zimowy",
            "data": {
                "university": "Politechnika Gdańska",
                "subject": "Podstawy Sterowania",
                "universities": ["Universidad de Alcala", "technical University of Ostrava", "Universidad Carlos III de Madrid", "Université de Lorraine"],
                "semester": ["zimowy"],
                "num_ects": [30],
                "languages": ["angielski", "polski"],
                "other": "brak",
            },
        },
        {
            "name": "Informatyka, dodatkowe wymagania",
            "data": {
                "university": "Politechnika Gdańska",
                "subject": "Programowanie Obiektowe",
                "universities": ["Vilnius University", "University of Hamburg", "University of Bologna"],
                "semester": ["letni"],
                "num_ects": [30],
                "languages": ["angielski"],
                "other": "brak",
            },
        },
    ],
    "scraping_judge": [
        {
            "name": "karta przedmiotu (oczekiwane: true)",
            "expected": True,
            "data": {"text": (
                "# Machine Learning\n\nCode: ML-101\nECTS: 5\nSemester: winter\n"
                "Language of instruction: English\n\n## Course description\n"
                "Introduction to supervised and unsupervised learning, "
                "evaluation metrics, overfitting and regularization."
            )},
        },
        {
            "name": "strona rekrutacji z nawigacją (oczekiwane: false)",
            "expected": False,
            "data": {"text": (
                "# Studia II stopnia - informacje o rekrutacji\n"
                "* Aktualności * Oferta edukacyjna * Akty prawne * Terminarz\n"
                "* Wymagane dokumenty * Limity * Kontakt"
            )},
        },
        {
            "name": "błąd 404 (oczekiwane: false)",
            "expected": False,
            "data": {"text": "404 Not Found. The page you requested could not be found."},
        },
    ],
    "course_matching": [
        {
            "name": "placeholder (prompt do dopracowania)",
            "data": {"text": "Kurs A: Machine Learning, 5 ECTS | Kurs B: Uczenie maszynowe, 6 ECTS"},
        },
    ],
}


def run_example(task, example):
    llm = which_llm(task, **example["data"])
    response = llm.system_message()
    if response is None:
        logger.error("[%s] %s: brak odpowiedzi z API", task, example["name"])
        return
    content = response.choices[0].message.content
    logger.info("[%s] %s\n%s", task, example["name"], content)
    logger.info(content)

    if task == "scraping_judge":
        try:
            verdict = json.loads(content)["is_course_card"]
        except (json.JSONDecodeError, KeyError):
            logger.warning("Niepoprawny JSON z sędziego")
            return
        status = "OK" if verdict == example["expected"] else "BŁĄD"
        logger.info("Oczekiwane: %s, otrzymane: %s -> %s", example["expected"], verdict, status)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=[*EXAMPLES, "all"], default="all")
    parser.add_argument("--start-server", action="store_true",
                        help="uruchom serwer llama.cpp na czas skryptu")
    args = parser.parse_args()

    tasks = list(EXAMPLES) if args.task == "all" else [args.task]

    def run_all():
        for task in tasks:
            for example in EXAMPLES[task]:
                run_example(task, example)

    if args.start_server:
        from app.llm.server import LlmServer
        with LlmServer("models/qwen2.5-3b-instruct-q4_k_m.gguf"):
            run_all()
    else:
        run_all()

if __name__ == "__main__":
    main()
