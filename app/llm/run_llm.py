import argparse
import json
import logging
from app import logging_config
import app.config as config
from app.llm import client
from app.llm.prompts import CARD_SCHEMA, get_prompt, reranker_prompt
from app.llm.server import LlmServer

logger = logging.getLogger("app.llm.run_llm")

CARD_EXAMPLES = [
    ("card", "# Machine Learning\n\nCode: ML-101\nECTS: 5\nSemester: winter\n"
             "Language of instruction: English\n\n## Course description\n"
             "Introduction to supervised and unsupervised learning, "
             "evaluation metrics, overfitting and regularization."),
    ("other", "404 Not Found. The page you requested could not be found."),
]

QUERY = "Fluid mechanics: hydrostatics, Bernoulli equation, laminar and turbulent flow."
GOOD = "Fluid Mechanics: flow of liquids and gases"
BAD = "Medieval French literature"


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



def check_embedding(server):
    """Embed a query and two documents, the relevant one should be closer."""
    server.load(config.EMB_MODEL)
    vectors = client.embed([QUERY, GOOD, BAD], config.EMB_MODEL)
    good = vectors[0] @ vectors[1]
    bad = vectors[0] @ vectors[2]
    if good <= bad:
        logger.warning("Embedding wrong answer: size %s, good %.3f, bad %.3f", vectors.shape[1], good, bad)
    else:
        logger.info("Embedding good answer: size %s, good %.3f, bad %.3f", vectors.shape[1], good, bad)
    


def check_reranker(server):
    """Score a relevant and an irrelevant document with the reranker through /completion."""
    server.load(config.RER_MODEL)
    good = client.yes_no_score(reranker_prompt(QUERY, GOOD), config.RER_MODEL)
    bad = client.yes_no_score(reranker_prompt(QUERY, BAD), config.RER_MODEL)
    if bad > good:
        logger.warning("Reranker wrong answer: good %.3f, bad %.3f", good, bad)
    else:
        logger.info("Reranker good answer: good %.3f, bad %.3f", good, bad)




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", choices = ["card", "emb", "rer", "all"], default = "all")
    parser.add_argument("--models-max", type = int, default = 1)
    args = parser.parse_args()

    checks = {"card": check_card_judge, "emb": check_embedding, "rer": check_reranker}
    names = list(checks) if args.check == "all" else [args.check]

    with LlmServer(models_max = args.models_max) as server:
        for name in names:
            try:
                checks[name](server)
            except (RuntimeError, TimeoutError) as e:
                logger.error("Check %s failed: %s", name, e)


if __name__ == "__main__":
    main()
