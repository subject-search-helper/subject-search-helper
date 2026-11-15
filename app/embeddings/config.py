"""Stores configuration for embedding and reranker models."""

MODELS = {
    "labse": {
        "name": "sentence-transformers/LaBSE",
        "uses_prefixes": False,
        "task_types": ["field_recognition", "matching"],
    },
    "e5": {
        "name": "intfloat/multilingual-e5-large",
        "uses_prefixes": True,
        "task_types": ["matching"],
    },
}

RERANKER_MODELS = {
    "bge": {
        "name": "BAAI/bge-reranker-v2-m3",
        "max_length": 1024,
        "top_k": None,
    },
    "jina": {
        "name": "jinaai/jina-reranker-v2-base-multilingual",
        "max_length": 1024,
        "top_k": None,
    },
}

ACTIVE_RERANKER = "bge"
RERANKER = RERANKER_MODELS[ACTIVE_RERANKER]

ACTIVE_MODELS = {
    "field_recognition": "labse",
    "matching": "e5",
}

RANKING = "e5_ft+bge_ft"
USE_FINETUNED = True
