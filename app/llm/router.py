from app.llm.base import Llm

def which_llm(task, Student_info):

    MODELS = {
        "system": "llama-3.1-8b-instant", 
        "analyzer": "llama-3.3-70b-versatile",
    }

    model = MODELS[task]
    llm = Llm(model, Student_info)

    return llm