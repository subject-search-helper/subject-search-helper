"""Stores configuration for embedding models: model name, device (GPU/CPU) and batch size."""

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

# Active models for a given task (initially LaBSE for testing)
ACTIVE_MODELS = {
    "field_recognition": "labse",
    "matching": "labse",
}
