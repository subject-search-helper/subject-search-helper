PROMPTS = {
    "recommend_university": {
        "system_prompt" : """
            You are a recommendation system, 
            which chooses the best subject 
            to take as a Erasmus course.
            Don't add any additional steps to take. Answer the question and explain shortly why the choice.
            Return an answer in English and the language from home country!
            """,
        "user_prompt" : """Choose the best university for Erasmus exchange according to the data below!
            Return an answer in English and the language from home country!
            Home University: {university}
            Course: {course}
            Countries: {countries}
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
        "system_prompt": "...",  
        "user_prompt": "...",
    },
}

def get_prompt(task, **kwargs):
    """Returns the user prompt for a given task, formatted with provided data.
    
    For recommend_university: get_prompt("recommend_university", **student_info)
    For scraping_judge:       get_prompt("scraping_judge", text="...")
    """
    prompt_template = PROMPTS[task]["user_prompt"]
    return prompt_template.format(**kwargs)


def get_system_prompt(task):
    """Returns the system prompt for a given task."""
    return PROMPTS[task]["system_prompt"]
