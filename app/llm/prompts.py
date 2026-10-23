import logging

logger = logging.getLogger(__name__)

PROMPTS = {
    "recommend_university": {
        "system_prompt": """
            You are a recommendation system, 
            which chooses the best subject 
            to take as a Erasmus course.
            Don't add any additional steps to take. Answer the question and explain shortly why the choice.
            Return an answer in English!
            """,
        "user_prompt": """Choose the best subject from given universities for Erasmus exchange according to the data below!
            Return an answer in English!
            Home University: {university}
            Subject: {subject}
            Universities: {universities}
            Semester: {semester}
            Number of ECTS: {num_ects}
            Languages: {languages}
            Other: {other}
            """,
    },
    "scraping_judge": {
        "system_prompt": """You are a system evaluating web scraping results.
            You receive the content of a webpage (or a fragment of it) obtained automatically
            during the scraping of a university website.

            Your task is to evaluate whether the provided content is actually a course syllabus
            (course card), and not, for example, a 404 error page, a login page, a privacy policy, 
            a navigation menu, or other unrelated content.

            Respond EXCLUSIVELY in JSON format, without any additional text, using exactly
            this structure:
            {"is_course_card": true/false, "reason": "short justification"}
            """,
        "user_prompt": """Content to evaluate:
            ---
            {text}
            ---
            Is the above content a course syllabus? Respond in JSON format.""",
    },
    "course_matching": {
        "system_prompt": "You are a course matching assistant.",
        "user_prompt": "Match the following courses: {text}",
    },
}


def get_prompt(task, **kwargs):
    """Returns the user prompt for a given task, formatted with provided data.

    For recommend_university: get_prompt("recommend_university", **student_info)
    For scraping_judge:       get_prompt("scraping_judge", text="...")
    """
    if task not in PROMPTS:
        logger.error(f"Task '{task}' not found in PROMPTS. Available tasks: {list(PROMPTS.keys())}")
        raise KeyError(f"Unknown task: {task}")

    prompt_template = PROMPTS[task]["user_prompt"]
    try:
        return prompt_template.format(**kwargs)
    except KeyError as e:
        logger.error(f"Missing required parameter {e} for task prompt '{task}'")
        raise


def get_system_prompt(task):
    """
    Returns the system prompt for a given task.

    Args:
        task: name of the task (recommend_university, scraping_judge, course_matching)

    Returns:
        str: System prompt for the given task.
    """
    if task not in PROMPTS:
        logger.error(f"Task '{task}' not found in PROMPTS. Available tasks: {list(PROMPTS.keys())}")
        raise KeyError(f"Unknown task: {task}")

    return PROMPTS[task]["system_prompt"]
