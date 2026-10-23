"""Stores configuration for embedding and reranker models: model name, device (GPU/CPU) and batch size."""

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
        "max_length": 512,
        "top_k": 50,
    }
}

ACTIVE_RERANKER = "bge"
RERANKER = RERANKER_MODELS["bge"]

ACTIVE_MODELS = {
    "field_recognition": "labse",
    "matching": "e5",
}
