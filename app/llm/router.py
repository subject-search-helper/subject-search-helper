import logging
import os
from app.llm.base import Llm

logger = logging.getLogger(__name__)


def which_llm(task, **data):
    """
    Returns an Llm instance for the given task.

    Args:
        task: name of the task (recommend_university, scraping_judge, course_matching)
        **data: data to be passed to the Llm instance

    Returns:
        Llm: Llm instance for the given task
    """
    base_url = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
    model_name = os.getenv("LLM_MODEL_NAME", "qwen2.5-3b-instruct")

    MODELS = {
        "recommend_university": {"model": model_name, "base_url": base_url},
        "scraping_judge": {"model": model_name, "base_url": base_url},
        "course_matching": {"model": model_name, "base_url": base_url},
    }

    try:
        model = MODELS[task]
    except KeyError:
        logger.error(f"Unknown task '{task}'. Available tasks: {list(MODELS.keys())}")
        raise ValueError(f"Unknown task '{task}'. Available tasks: {list(MODELS.keys())}")

    logger.debug(f"Routing task '{task}' to model '{model['model']}' at '{model['base_url']}'")
    return Llm(model, task, **data)
