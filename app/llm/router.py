from app.llm.base import Llm

def which_llm(task, Student_info):

    MODELS = {
        "system": "openai/gpt-oss-20b", 
        "analyzer": "openai/gpt-oss-120b",
    }

    model = MODELS[task]
    llm = Llm(model, Student_info)

    return llm