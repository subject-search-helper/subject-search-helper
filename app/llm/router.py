from app.llm.base import Llm

def which_llm(task, **data):

    MODELS = {
        "recommend_university": {"model": "qwen2.5-3b-instruct", "base_url": "http://localhost:8000/v1"},
        "scraping_judge": {"model": "qwen2.5-3b-instruct", "base_url": "http://localhost:8000/v1"},
        "course_matching": {"model": "qwen2.5-3b-instruct", "base_url": "http://localhost:8000/v1"},
    }

    model = MODELS[task]
    llm = Llm(model, task, **data)

    return llm